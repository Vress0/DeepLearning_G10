"""Check each cumulative G10 report against separate reads of the matching archives."""
import numpy as np
import pandas as pd
import pytest

from evaluate_v9_lora import compare
from inputs import LAB, PRIV, PUB, load_s3
from lora_v9 import by_class, read_original, summarize


def test_lora_paired_counts():
    valid = pd.DataFrame(dict(id=['01','02','03','04'], model=list('abab'),
                              prompt_id=[1,1,2,2]), index=[9,6,3,1])
    preds = pd.DataFrame(dict(word=list('baab'), lora=list('bbba'), blend=list('abaa')), index=valid.index)
    summary = summarize(valid, preds, 'example')
    assert (summary['rescued'],summary['lost']) == (2,1)
    assert (summary['prompts_up'],summary['prompts_down']) == (1,1)
    assert summary['delta_pp'] == 25
    classes = by_class(valid, preds)
    assert classes.net.sum() == 1 and classes.delta_pp.mean() == 25
    with pytest.raises(ValueError, match='misaligned'):
        summarize(valid, preds.iloc[::-1], 'wrong_order')


@pytest.mark.parametrize('folds', [(0, 1), (0, 1, 2), (0, 1, 2, 4), (2, 3, 4), (0, 1, 2, 3, 4)])
def test_original_lora_reports(folds):
    if not all((LAB/f'local/g10_v6_fold{f}.zip').is_file() for f in folds):
        pytest.skip(f'Requires local archives for {folds}')
    prefix = 'lora_v9_' + ''.join(map(str, folds))
    results = pd.read_csv(PUB/f'{prefix}_paired.csv').set_index('scope')
    for f in folds:
        ref = compare(LAB/f'local/g10_v6_fold{f}.zip', f).iloc[0]
        actual = results.loc[f'fold{f}']
        np.testing.assert_allclose([actual.word_ba,actual.blend_ba,actual.delta_pp,actual.lower_pp,actual.upper_pp],
                                   [ref.v9_ba,ref.blend_ba,100*ref.oof_delta,100*ref.lower,100*ref.upper])
        assert (actual.rows,actual.rescued,actual.lost) == (ref.rows,ref.rescued,ref.lost)
    pooled = results.loc['pooled']
    classes = pd.read_csv(PUB/f'{prefix}_classes.csv')
    assert len(classes) == 18 and pooled.rows == classes.support.sum() == 540*len(folds)-(0 in folds)
    assert pooled.prompts == 30*len(folds)
    for name in ('word','lora','blend'):
        expected = (classes[name+'_correct'] / classes.support).mean()
        np.testing.assert_allclose(pooled[name+'_ba'], expected)
    assert pooled.rescued - pooled.lost == classes.net.sum()
    np.testing.assert_allclose(pooled.delta_pp, classes.delta_pp.mean())
    runs = pd.read_csv(PUB/f'{prefix}_runs.csv')
    assert len(runs)==37*len(folds) and not runs.duplicated(['case','fold','seed']).any()
    assert set(runs.fold) == set(folds)
    if len(folds)<5:
        complete = pd.read_csv(PUB/'lora_v9_01234_runs.csv')
        pd.testing.assert_frame_equal(complete[complete.fold.isin(folds)].reset_index(drop=True), runs)
    if 0 not in folds:
        return
    old = pd.read_csv(PUB/'owner_lora_fold0.csv').set_index('case')
    f0 = runs[runs.fold==0].groupby('case')[['word','blend']].mean()
    np.testing.assert_allclose(f0.loc[old.index], old)


def test_pooled_from_five_archives():
    """Reconstruct pooled metrics from saved probabilities, without the batch simulator."""
    paths = [LAB/f'local/g10_v6_fold{f}.zip' for f in range(5)]
    if not all(path.is_file() for path in paths):
        pytest.skip('Requires the five private LoRA archives')
    data, labels, _ = load_s3()
    assert len(data) == data.id.nunique() == 2699
    assert data.prompt_id.nunique() == 150 and data.groupby('prompt_id').fold.nunique().eq(1).all()
    with np.load(PRIV/'v9_oof.npz', allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['labels'], labels)
        word = pd.DataFrame(cache['Word'], index=cache['ids']).loc[data.id].to_numpy()
    q = np.full(word.shape, np.nan)
    for fold, path in enumerate(paths):
        q[data.fold == fold] = read_original(path, fold, data, labels)
    assert np.isfinite(q).all()
    pred = pd.DataFrame({name:labels[p.argmax(1)] for name,p in
                         [('word',word),('lora',q),('blend',.8*word+.2*q)]}, index=data.index)
    actual = pd.DataFrame([summarize(data, pred, 'pooled')])
    saved = pd.read_csv(PUB/'lora_v9_01234_paired.csv').tail(1).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, saved)
