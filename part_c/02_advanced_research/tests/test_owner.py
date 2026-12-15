"""Local smoke test: no authentication, network, GPU, or real Colab session required."""
import sys
from types import SimpleNamespace

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

from build_owner_modernbert import BOOK, build
from evaluate import ROOT, load_s3
from evaluate_owner import compare, read_probs
import owner_modernbert as mb
from owner_weights import weighted_scores
from matching import match_probabilities


def test_owner_weights():
    x = np.arange(12).reshape(4,3)/10
    g = np.array([1,1,-1,-1])
    np.testing.assert_allclose(weighted_scores(x, -x, g, 50), match_probabilities(x*0, g))
    np.testing.assert_allclose(weighted_scores(x, -x, g, 65), match_probabilities(.3*x, g))
    with pytest.raises(ValueError):
        weighted_scores(x, -x, g, 200)


def test_owner_workflow(monkeypatch, tmp_path):
    book = nbformat.read(BOOK, 4)
    nbformat.validate(book)
    assert book == build()
    assert book.cells[-1].source.startswith('RUN_FULL = False')
    assert all(not c.outputs and c.execution_count is None for c in book.cells if c.cell_type=='code')
    cls = ModernBertForSequenceClassification
    cfg = ModernBertConfig(vocab_size=48, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                           cls_token_id=1,sep_token_id=2,hidden_size=16,intermediate_size=24,
                           num_attention_heads=2,num_hidden_layers=2,num_labels=18,
                           classifier_pooling='mean',attn_implementation='sdpa')
    cls(cfg).save_pretrained(tmp_path)
    train_csv = (ROOT.parent/'name-that-llm/train.csv').read_bytes()
    downloaded = []
    monkeypatch.setitem(sys.modules, 'google.colab', SimpleNamespace(files=SimpleNamespace(
        upload=lambda:{'train.csv':train_csv}, download=downloaded.append)))
    monkeypatch.chdir(tmp_path)
    ns = {'gc':__import__('gc')}
    exec(book.cells[3].source, ns)
    exec(book.cells[5].source, ns)
    assert len(ns['tr']) == 2160 and len(ns['va']) == 539
    assert not set(ns['tr'].prompt_id) & set(ns['va'].prompt_id)
    load = ns['fresh_model']
    def small(labels, device, cached=False):
        ns['MODEL'] = str(tmp_path)
        try:
            return load(labels, 'cpu', True)
        finally:
            ns['MODEL'] = mb.MODEL
    def tokenize(texts, **kw):
        return {'input_ids':[[1,len(t)%42+3,2] for t in texts]}
    ns.update(fresh_model=small,AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:tokenize))
    exec(book.cells[7].source, ns)
    exec(book.cells[-1].source, ns)
    assert ns['ready'] and not downloaded and not (tmp_path/mb.OUTFILE).exists()
    exec(book.cells[-1].source.replace('RUN_FULL = False','RUN_FULL = True'), ns)
    assert downloaded == [mb.OUTFILE] and not ns['ready']
    path = tmp_path/mb.OUTFILE
    scores = compare(path).iloc[0]
    assert scores.rows == 539 and scores.v9_ba == pytest.approx(.6153895275)
    data, labels, _ = load_s3()
    valid = data.loc[data.fold==0]
    with np.load(path, allow_pickle=False) as z:
        original = dict(z)
    expected = pd.DataFrame(original['probs'], index=original['ids']).loc[valid.id]
    np.testing.assert_allclose(read_probs(path, valid, labels), expected)
    for change in [dict(fold=1),dict(ids=np.repeat('bad',539)),dict(labels=labels[::-1].astype(str)),
                   dict(probs=np.zeros((539,18))),dict(steps=3)]:
        np.savez(path, **{**original, **change})
        with pytest.raises(ValueError):
            read_probs(path,valid,labels)
