"""Exercise the local grader without competition data or model weights."""
import nbformat
import numpy as np
import pandas as pd
import pytest

from simulate_submission import grade, holdout, rerun, simulation_assets, validate, write_inputs


def test_only_local_nltk_cache_is_isolated(tmp_path):
    source = tmp_path / 'assets'
    source.mkdir()
    target = tmp_path / 'staged'
    manifest = source / 'MANIFEST.sha256'
    bundled = 'code/stylo_kit/nltk_data/tokenizers/english'
    local = 'code/nltk_data/tokenizers/punkt_tab.zip'
    unexpected = 'code/other.py'
    manifest.write_text(f'abc  {bundled}\n')
    assert simulation_assets(source, target) == source
    for name in (bundled, local, unexpected):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    assert simulation_assets(source, target) == target
    assert (source / local).read_text() == local
    assert not (target / local).exists()
    for name in (bundled, unexpected, 'MANIFEST.sha256'):
        assert (target / name).read_bytes() == (source / name).read_bytes()
    manifest.write_text(f'abc  {bundled}\ndef  {local}\n')
    assert simulation_assets(source, tmp_path / 'second') == source


def fixture_data():
    data = pd.DataFrame([dict(id=f'{q:02}-{m:02}', prompt_id=f'p{q}', text=f't{q}-{m}',
                              model=f'm{m}') for q in range(10) for m in range(18)])
    folds = pd.Series({f'p{q}': q // 5 for q in range(10)})
    return data, folds


def test_hidden_inputs_and_fresh_notebook(tmp_path, capsys):
    train, hidden = holdout(*fixture_data(), 0, None, 42)
    assert set(train.prompt_id).isdisjoint(hidden.prompt_id)
    inputs = tmp_path / 'input'
    write_inputs(inputs, train, hidden)
    test = pd.read_csv(inputs / 'test.csv')
    assert list(test) == ['id', 'text']
    assert test.id.tolist() == hidden.id.tolist()
    sample = pd.read_parquet(inputs / 'sample_submission.parquet')
    assert sample.model.nunique() == 1
    output = tmp_path / 'output'
    output.mkdir()
    book = tmp_path / 'mock.ipynb'
    nbformat.write(nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_code_cell("print('Qwen 1 / 90')"),
        nbformat.v4.new_code_cell("import os, pandas as pd\ntest = pd.read_csv(os.environ['NTL_TEST_CSV'])"),
        nbformat.v4.new_code_cell("test[['id']].assign(model='m0').to_parquet('submission.parquet', index=False)")
    ]), book)
    rerun(book, inputs, output)
    assert 'Qwen 1 / 90' in capsys.readouterr().out
    assert 'Qwen 1 / 90' in (output / 'notebook.log').read_text()
    pred = validate(output / 'submission.parquet', hidden.id, train.model.unique())
    scores = grade(hidden, pred, 42)
    assert scores['public']['rows'] == 36 and scores['private']['rows'] == 54
    assert scores['all']['ba'] == pytest.approx(1 / 18)


def test_grade_by_id_and_class(tmp_path):
    _, hidden = holdout(*fixture_data(), 0, None, 42)
    hidden = pd.concat([hidden, hidden[hidden.model == 'm0'].assign(id=lambda x: x.id + 'x')])
    path = tmp_path / 'submission.parquet'
    frame = hidden[['id','model']].iloc[::-1].copy()
    frame.loc[frame.model == 'm0', 'model'] = 'm1'
    frame.to_parquet(path, index=False)
    pred = validate(path, hidden.id, hidden.model.unique())
    assert grade(hidden, pred, 42)['all']['ba'] == pytest.approx(17 / 18)


def test_reject_bad_submission(tmp_path):
    path = tmp_path / 'submission.parquet'
    good = pd.DataFrame({'id':['00','01'], 'model':['m0','m1']})
    with pytest.raises(ValueError):
        validate(path, good.id, good.model)
    for bad in [good.iloc[:1], good.assign(id='00'), good.assign(id=['00','02']),
                good.assign(model='unknown'), good.assign(model=[None,'m0']),
                good[['model','id']], good[['id']], good.assign(extra=1)]:
        bad.to_parquet(path, index=False)
        with pytest.raises(ValueError):
            validate(path, good.id, good.model)


def test_sampling_and_missing_classes():
    data, folds = fixture_data()
    _, a = holdout(data, folds, 0, 2, 7)
    _, b = holdout(data, folds, 0, 2, 7)
    pd.testing.assert_frame_equal(a, b)
    assert (a.groupby('prompt_id').size() == 2).all()
    assert grade(a, np.array(a.model), 7)['all']['ba'] is None
    with pytest.raises(ValueError):
        holdout(data, folds.iloc[1:], 0, None, 7)


def test_failure_preserves_log(tmp_path):
    book = tmp_path / 'fail.ipynb'
    nbformat.write(nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('## Test header'),
        nbformat.v4.new_code_cell("raise ValueError('bad cell')"),
    ]), book)
    with pytest.raises(RuntimeError, match='bad cell'):
        rerun(book, tmp_path, tmp_path)
    assert 'Test header' in (tmp_path / 'notebook.log').read_text()
    assert not (tmp_path / 'submission.parquet').exists()
