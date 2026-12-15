from copy import deepcopy
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from peft import get_peft_model_state_dict
from transformers import Qwen2Config, Qwen2ForSequenceClassification

import build_v9_lora as builder
import v6_lora
import v9_lora_inference as deploy


def test_inference_matches_peft():
    torch.manual_seed(42)
    cfg = Qwen2Config(vocab_size=66, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,num_labels=18)
    base = Qwen2ForSequenceClassification(cfg).eval()
    original = deepcopy(base.model)
    ids = [[2,5,8], [5,3], [1,6,3,4,2], [8], [3,9,21,12], [9,2]]
    samples = [(row,0) for row in ids]
    refs, states = [], []
    for fold in range(5):
        peft = v6_lora.adapt(deepcopy(base))
        with torch.no_grad():
            for param in peft.parameters():
                if param.requires_grad:
                    param.normal_(std=.1)
        refs.append(v6_lora.predict(peft,samples))
        w = get_peft_model_state_dict(peft)
        states.append({k.removeprefix('base_model.model.'):v for k,v in w.items()})
    emb = original.get_input_embeddings()
    original.set_input_embeddings(torch.nn.Identity())
    for n,bs in [(6,3),(1,8)]:
        actual = deploy.v9l_predict(original,emb,ids[:n],0,states,18,bs)
        np.testing.assert_allclose(actual,np.mean(refs,axis=0)[:n],atol=1e-6)
    assert not any(m._forward_hooks for m in original.modules())
    bad = [dict(states[0],extra=True)]+states[1:]
    with pytest.raises(ValueError,match='非預期'):
        deploy.v9l_predict(original,emb,ids,0,bad,18,1)
    assert not any(m._forward_hooks for m in original.modules())


def test_trim_and_mixing():
    def fake(texts,**kw):
        assert not kw['add_special_tokens']
        return dict(input_ids=[list(range(n)) for n in texts])
    fake.eos_token_id=120
    tokens=deploy.v9l_tokens([0,512,700],fake)
    assert tokens==[[120],list(range(512)),list(range(256))+list(range(444,700))]
    w,l=np.eye(18)[[0]],np.eye(18)[[1]]
    np.testing.assert_allclose(deploy.v9l_mix(w,l)[0,:2],[.8,.2])
    for invalid in [l*2,l[:,:17],l*-1,l*np.nan]:
        with pytest.raises(ValueError):
            deploy.v9l_mix(w,invalid)


def test_verified_notebook_and_private_pack():
    p = builder.PACK/deploy.V9L_FILE
    if not p.is_file():
        pytest.skip('Local adapters required')
    fingerprint = deploy.v9l_sha(p)
    book = nbformat.read(builder.TARGET,4)
    assert book==builder.build(fingerprint)
    joined='\n'.join(c.source for c in book.cells)
    assert 'oof.csv' not in joined and '/Users/' not in joined and '.zip' not in joined
    assert joined.count("combined = v9l_mix(combined, lora7_probs)")==1
    assert joined.index('lora7_probs, lora7_log =') < joined.index('SP.load_encoder(')
    with pytest.raises(FileNotFoundError):
        deploy.v9l_read(builder.PACK,'0'*64,[])
    with pytest.raises(ValueError):
        deploy.v9l_read(builder.PACK,fingerprint,[])


def test_export_mixed_submission_for_one_and_full_size(tmp_path):
    book = nbformat.read(builder.TARGET,4)
    source = next(c.source for c in book.cells if 'sub.to_parquet(' in c.source)
    labels = [f'label{i}' for i in range(18)]
    for n in (1,4000):
        ids = [f'{i:012d}' for i in range(n)]
        pred = np.array(labels)[np.arange(n)%18]
        ctx = dict(test=pd.DataFrame({'id':ids}),pd=pd,np=np,json=json,n_te=n,
                   OUT_DIR=tmp_path, COMP_DIR=tmp_path, MODEL_ORDER=labels,pred=pred)
        exec(source,ctx)
        result = pd.read_parquet(tmp_path/'submission.parquet')
        assert result.id.tolist()==ids and result.model.tolist()==pred.tolist()
