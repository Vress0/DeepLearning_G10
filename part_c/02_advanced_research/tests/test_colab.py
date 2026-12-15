from pathlib import Path
from hashlib import sha256
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
import evaluate_v5 as v5


def test_statistics_shift_padding_and_entropy():
    book = nbformat.read(Path(__file__).resolve().parents[1] / '02_qwen_features/notebooks/g10_v5_colab.ipynb', 4)
    nbformat.validate(book)
    ns = dict(torch=torch, np=np)
    for cell in book.cells:
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
            if 'def token_statistics' in cell.source:
                exec(cell.source, ns)
    ids = torch.tensor([[5, 2, 1, 0], [0, 5, 6, 3]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    logits = torch.zeros(2, 4, 12)
    logits[0,0,2] = logits[0,1,1] = 3
    logits[0,2,0] = -40
    values = ns['token_statistics'](logits, ids, mask)
    np.testing.assert_allclose(values[0,:3], [np.log(np.exp(3)+11)-3,0,np.log(np.exp(3)+11)-3], atol=1e-6)
    np.testing.assert_allclose(values[0,-2:], 1)
    np.testing.assert_allclose(values[1,[0,3]], np.log(12), atol=1e-6)
    assert any('RUN_FULL = False' in c.source for c in book.cells)


def test_feature_import(tmp_path, monkeypatch):
    file = tmp_path / 'input.csv'
    file.write_text('id,text\n01,foo\n02,bar\n')
    monkeypatch.setattr(v5, 'INPUT', file)
    features = pd.DataFrame({key:[.2,.5] for key in v5.COLS})
    features['id'] = ['02','01']
    features['input_sha256'] = sha256(file.read_bytes()).hexdigest()
    path = tmp_path / 'features.csv'
    features.to_csv(path,index=False)
    assert v5.read_features(path, ['01','02'])[0,0] == .5
    features['id'] = '02'
    features.to_csv(path,index=False)
    with pytest.raises(ValueError):
        v5.read_features(path, ['01','02'])
