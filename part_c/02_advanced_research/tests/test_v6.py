from copy import deepcopy
from hashlib import sha256
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from peft import PeftModel
from transformers import Qwen2Config, Qwen2ForSequenceClassification, set_seed

import v6_lora as v
import build_v6
from build_v6 import ROOT


def test_notebook_and_folds(tmp_path, monkeypatch):
    book = nbformat.read(ROOT/'04_lora_finetuning/notebooks/g10_v6_colab.ipynb', as_version=4)
    nbformat.validate(book)
    for c in book.cells:
        if c.cell_type == 'code':
            compile(c.source, c.id, 'exec')
    assert book.cells[3].source == (ROOT/'04_lora_finetuning/models/v6_lora.py').read_text().strip()
    assert book.cells[-1].source.startswith('RUN_FULL = False')
    from evaluate import load_s3
    data, labels, _ = load_s3()
    monkeypatch.setattr(build_v6, 'INPUT', tmp_path/'input.csv')
    build_v6.prepare()
    raw = build_v6.INPUT.read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest in book.cells[5].source and repr(labels.tolist()) in book.cells[5].source
    for fold in range(5):
        tr, va = v.split_input(raw, digest, labels, fold)
        assert set(tr.prompt_id).isdisjoint(va.prompt_id)
        assert set(va.id) == set(data[data.fold == fold].id)
    with pytest.raises(ValueError):
        v.split_input(raw + b' ', digest, labels, 0)


def test_cpu_roundtrip(tmp_path):
    set_seed(v.SEED)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, num_labels=18)
    base = Qwen2ForSequenceClassification(cfg)
    fresh = deepcopy(base)
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant':False})
    model = v.adapt(base)
    samples = [([2, i+3, 5] + [6]*(i%3), i%18) for i in range(48)]
    initial = {n: p.detach().clone() for n,p in model.named_parameters()}
    v.pilot(model, samples)
    assert all(torch.equal(p,initial[n]) for n,p in model.named_parameters())
    v.fit(model, samples[:19], epochs=2)
    changed = [n for n,p in model.named_parameters() if not torch.equal(p, initial[n])]
    assert any('lora_' in n for n in changed) and any('.score.' in n for n in changed)
    assert all('lora_' in n or '.score.' in n for n in changed)
    valid = pd.DataFrame({'id': ['01','02','03']})
    probs = v.predict(model, samples[-3:])
    labels = [str(i) for i in range(18)]
    path = v.export_run(tmp_path, model, valid, probs, labels, 0, 'test')
    with ZipFile(path) as z:
        assert set(z.namelist()) == {'run.json','oof.csv','adapter_config.json','adapter_model.safetensors'}
    loaded = PeftModel.from_pretrained(fresh, str(path.with_suffix('')))
    np.testing.assert_allclose(v.predict(loaded, samples[-3:]), probs, atol=1e-6)


def test_archive_reader(tmp_path, monkeypatch):
    import evaluate_v6 as ev
    import json
    source = tmp_path/'input.csv'
    source.write_bytes(b'input')
    monkeypatch.setattr(ev, 'INPUT', source)
    data = pd.DataFrame({'id':['01','02','03'], 'fold':[0,0,1]})
    labels = ['a','b']
    path = tmp_path/'result.zip'
    meta = dict(base=v.BASE, revision=v.REV, labels=labels, seed=v.SEED, epochs=v.EPOCHS,
                max_length=v.LENGTH, input_sha256=sha256(b'input').hexdigest(),
                fold=0, adapter_sha256=sha256(b'weights').hexdigest())

    def write(csv):
        with ZipFile(path, 'w') as z:
            z.writestr('run.json', json.dumps(meta))
            z.writestr('adapter_model.safetensors', b'weights')
            z.writestr('oof.csv', csv)

    write('id,a,b\n02,1,0\n01,0.3,0.7')
    fold, p = ev.read_run(path, data, labels)
    assert fold == 0
    np.testing.assert_allclose(p, [[.3,.7],[1,0]])
    for bad in ['id,a,b\n01,1,0\n03,0,1', 'id,a,b\n01,1,0\n02,1,1']:
        write(bad)
        with pytest.raises(ValueError):
            ev.read_run(path, data, labels)
