"""T4 notebook checks. Mock only the Colab/CUDA boundaries, run training on a tiny CPU model."""
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import nbformat as nb
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForSequenceClassification

from build_t4 import build, TEAM, TARGET
from build_team import SOURCE
from evaluate import load_s3
from evaluate_v6 import read_run
from evaluate_v9_lora import compare


def test_fresh_t4_passes_setup(monkeypatch):
    book = nb.read(TARGET, 4)
    assert book == build()
    assert book.cells[5].source == nb.read(TEAM/'C_fold1.ipynb', 4).cells[5].source
    assert 'bfloat16' not in nb.writes(book)
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (14.5*2**30, 15*2**30))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'Tesla T4')
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: SimpleNamespace(free=235.6*2**30))
    monkeypatch.setattr(subprocess, 'check_call', calls.append)
    monkeypatch.setitem(sys.modules, 'bitsandbytes', SimpleNamespace(__version__='mock'))
    exec(book.cells[1].source, {})
    assert len(calls) == 1 and any(arg.startswith('bitsandbytes') for arg in calls[0])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='GPU'):
        exec(book.cells[1].source, {})


def test_quantized_loader_contract(monkeypatch):
    import transformers
    import peft
    ns = {}
    exec(build().cells[3].source, ns)
    monkeypatch.setattr(transformers, 'BitsAndBytesConfig', SimpleNamespace)
    monkeypatch.setattr(peft, 'prepare_model_for_kbit_training', lambda base, **kw: base)
    layer = object()
    base = SimpleNamespace(score=object(), is_loaded_in_4bit=True, modules=lambda: [layer])
    def load(*args, **kw):
        q = kw['quantization_config']
        assert q.load_in_4bit and q.bnb_4bit_quant_type == 'nf4' and q.bnb_4bit_use_double_quant
        assert q.bnb_4bit_compute_dtype == kw['dtype'] == torch.float16
        assert q.llm_int8_skip_modules == ['score'] and kw['device_map'] == {'': 0}
        return base
    ns.update(bnb=SimpleNamespace(nn=SimpleNamespace(Linear4bit=torch.nn.Linear)),
              AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load),
              adapt=lambda model: model)
    args = (SimpleNamespace(pad_token_id=0), list('ab'))
    with pytest.raises(RuntimeError, match='量化檢查'):
        ns['load_nf4'](*args)
    layer = torch.nn.Linear(4, 4)
    assert ns['load_nf4'](*args) is base
    base.score = layer
    with pytest.raises(RuntimeError, match='量化檢查'):
        ns['load_nf4'](*args)


def test_t4_cpu_roundtrip(monkeypatch, tmp_path):
    book = build()
    downloaded = []
    fake = ModuleType('google.colab')
    fake.files = SimpleNamespace(upload=lambda: {'train.csv': SOURCE.read_bytes()}, download=downloaded.append)
    monkeypatch.setitem(sys.modules, 'google.colab', fake)
    ns = {'bnb': SimpleNamespace(__version__='mock')}
    for i in (3, 5):
        exec(book.cells[i].source, ns)
    tr, va = ns['train'], ns['valid']
    assert ns['FOLD'] == 1 and (len(tr), len(va)) == (2159, 540)
    assert ns['BATCH'] == 1 and ns['EFFECTIVE'] == 16 and ns['EPOCHS'] == 2
    assert set(tr.prompt_id).isdisjoint(va.prompt_id) and va.prompt_id.nunique() == 30
    assert ns['LENGTH'] == 512
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, num_labels=18)
    model = ns['adapt'](Qwen2ForSequenceClassification(cfg))
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    def examples(n):
        return [([2, i % 30 + 3, 5], i % 18) for i in range(n)]
    ns.update(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(pad_token_id=0)),
              load_nf4=lambda *a: model, tokenize=lambda rows, *_: examples(49 if rows is tr else len(rows)))
    exec(book.cells[7].source, ns)
    assert all(torch.equal(p, initial[n]) for n, p in model.named_parameters())
    last = book.cells[-1].source
    exec(last, ns)
    assert not ns['trained'] and not downloaded
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'mock')
    full = last.replace('RUN_FULL = False', 'RUN_FULL = True').replace("'/content'", repr(str(tmp_path)))
    exec(full, ns)
    with pytest.raises(RuntimeError, match='已開始訓練'):
        exec(full, ns)
    archive = tmp_path/'g10_v6_t4_fold1.zip'
    assert downloaded == [str(archive)]
    data, labels, _ = load_s3()
    with pytest.raises(ValueError, match='T4'):
        read_run(archive, data, labels)
    fold, probs = read_run(archive, data, labels, t4=True)
    assert fold == 1 and probs.shape == (540, 18)
    np.testing.assert_allclose(probs.sum(1), 1., atol=1e-5)
    results = compare(archive, 1, t4=True).iloc[0]
    assert results.v9_ba == pytest.approx(.64444444) and results.candidate == 'V9_Word_QLoRA_T4'


def test_overflow_retries_same_example_once():
    ns = {}
    exec(build().cells[3].source, ns)
    param = torch.nn.Parameter(torch.tensor([.1, .4]))
    opt = torch.optim.SGD([param], lr=.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    attempts = []

    def forward(model, items):
        attempts.append(items)
        return param[None, :], torch.tensor([0])

    ns['forward_batch'] = forward
    param.register_hook(lambda g: g * float('inf') if len(attempts) == 1 else g)
    ns['train_step'](None, [3, 7], [1], opt, scaler, [param])
    assert attempts == [[7], [7]] and scaler.get_scale() == 64
    assert torch.isfinite(param).all() and param[0] > .1
