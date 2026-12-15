from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

from build_team import ROOT, TEAM, SOURCE, JOBS
import evaluate_team as ev
from qwen_v5 import locate_qwen, extract_qwen
from v7 import cluster_v7, calibrators, scores_v7
from relative_style import fit_style, style_scores, content_vectors, reliable_groups
from joint import infer_groups


def test_v5_batch_and_notebook(tmp_path):
    book = nbformat.read(ROOT/'06_kaggle_submission/notebooks/g10_v5_qwen.ipynb',4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
    assert (ROOT/'02_qwen_features/features/qwen_v5.py').read_text() in book.cells[20].source
    assert 'run_qwen(train.text.tolist(), texts' in book.cells[21].source
    model=Qwen2ForCausalLM(Qwen2Config(hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,vocab_size=32,pad_token_id=0)).eval()

    class Tokenizer:
        pad_token_id=0
        def __call__(self,t,**kw):
            assert kw['max_length']==512 and not kw['add_special_tokens']
            return dict(input_ids=t)

    seq = [[3,4,9],[8],[2,4],[8,5,6,7,2]]
    single = extract_qwen(seq,Tokenizer(),model,'cpu',1)
    batch = extract_qwen(seq,Tokenizer(),model,'cpu',4)
    np.testing.assert_allclose(single,batch,atol=2e-6)
    assert np.isnan(batch[1]).all()
    for i in (0,2,3):
        ids=torch.tensor([seq[i]])
        with torch.inference_mode():
            logits=model(input_ids=ids,use_cache=False).logits[0,:-1]
            direct=torch.nn.functional.cross_entropy(logits,ids[0,1:],reduction='none')
        np.testing.assert_allclose(single[i,:3],[direct.mean(), direct.std(unbiased=False),
                                                direct.quantile(.9)],atol=1e-5)
    with pytest.raises(FileNotFoundError):
        locate_qwen(tmp_path)


def test_v7_same_as_v5_before_changes():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(48,6))
    y=np.tile(['aa','bb','cc'],16)
    prompts=np.repeat(np.arange(16),3)
    labels=['aa','cc','bb']
    models=fit_style(x,y,prompts,labels)
    texts=['green apple','green apple','river bridge','river bridge','pear']
    base=rng.normal(size=(5,3))
    g=infer_groups(texts)
    vec=content_vectors(texts)
    expected=style_scores(models,x[:5],base,vec,g)
    np.testing.assert_allclose(expected,scores_v7(models,None,x[:5],base,reliable_groups(vec,g,3)))
    cal=calibrators(x,y,prompts,labels)
    result=scores_v7(models,cal,x[:5],base,cluster_v7(texts))
    np.testing.assert_allclose(result.sum(1),1)
    for rows in (['one'],['',''],['nobody','knows'],['identical']*32):
        assert np.all(cluster_v7(rows)==-1)


def team_run(monkeypatch):
    fake=ModuleType('google.colab')
    fake.files=SimpleNamespace(upload=lambda:{'train.csv':SOURCE.read_bytes()},download=lambda p:None)
    monkeypatch.setitem(sys.modules,'google.colab',fake)
    return {}


@pytest.mark.parametrize('fold',range(1,5))
def test_member_folds(fold,monkeypatch):
    ns=team_run(monkeypatch)
    b=nbformat.read(TEAM/f'C_fold{fold}.ipynb',4)
    exec(b.cells[3].source,ns)
    exec(b.cells[5].source,ns)
    assert ns['FOLD']==fold and set(ns['valid'].fold)=={fold}
    assert len(ns['valid'])==540
    assert b.cells[-1].source.startswith('RUN_FULL = False')
    assert f'fold{fold}.zip' in b.cells[8].source


@pytest.mark.parametrize('job,name',[('A','SmolLM2'),('B','Qwen05'),('Qwen7B','owner')])
def test_member_outputs(job,name,monkeypatch,tmp_path):
    ns=team_run(monkeypatch)
    if job=='Qwen7B':
        b=nbformat.read(ROOT/'02_qwen_features/notebooks/g10_owner_qwen7b.ipynb',4)
        raw=pd.read_csv(SOURCE,dtype=str,keep_default_na=False)[['id','text']].to_csv(index=False).encode()
        sys.modules['google.colab'].files.upload=lambda:{'g10_texts.csv':raw}
        assert '20 * 2**30' in b.cells[1].source
    else:
        b=nbformat.read(TEAM/f'{job}_{name}.ipynb',4)
    assert all(v in b.cells[5].source for v in JOBS[job])
    exec(b.cells[3].source,ns)
    d=ns['data']
    assert list(d.columns)==['id','text']
    monkeypatch.chdir(tmp_path)
    texts=tmp_path/'input.csv'
    pd.read_csv(SOURCE,dtype=str,keep_default_na=False)[['id','text']].to_csv(texts,index=False)
    monkeypatch.setattr(ev,'TEXTS',texts)
    def measure(df):
        result=df[['id']].copy()
        for key in ev.COLS:
            result[key]=.2
        result['nll']=df.index*.001
        result['input_sha256']=ns['digest']
        return result
    model,rev=JOBS[job]
    ns.update(MODEL=model,REV=rev,model=SimpleNamespace(config=SimpleNamespace(_commit_hash=rev)),
              DTYPE=torch.float16,BATCH=4,pilot=measure(d.iloc[:64]),measure=measure)
    src=b.cells[-1].source
    assert src.startswith('RUN_FULL = False')
    exec(src.replace('RUN_FULL = False','RUN_FULL = True').replace("Path('/content')","Path('.')"),ns)
    p=Path(f'g10_{job}.csv')
    ids=d.id.iloc[::-1]
    task,x=ev.read_job(p,ids)
    assert task==job and x.shape==(2699,6) and x[0,0]==pytest.approx(2.698)
    with pytest.raises(ValueError):
        ev.collect([p,p],d,None)
    tampered=pd.read_csv(p,dtype={'id':str})
    tampered.loc[0,'revision']='wrong'
    tampered.to_csv(p,index=False)
    with pytest.raises(ValueError):
        ev.read_job(p,ids)


def test_v7_notebook_matches_compared_scores():
    book=nbformat.read(ROOT/'06_kaggle_submission/notebooks/g10_v7_consensus.ipynb',4)
    nbformat.validate(book)
    ns={}
    for i in (19,20):
        exec(book.cells[i].source,ns)
    rng=np.random.default_rng(1997)
    x=rng.normal(size=(36,4))
    texts=['winter snow','winter snow ice','river boat','river boat bridge','rare']
    models=fit_style(x[:30],np.tile(['a','b','c'],10),np.repeat(np.arange(10),3),list('abc'))
    base=rng.normal(size=(5,3))
    vectors,groups=content_vectors(texts),infer_groups(texts)
    ns.update(texts=texts,features_v5=x[:35],models_v5=models,n_tr=30,combined=base.copy(),
              USE_GROUPS=True,vectors=vectors,groups=groups)
    code=book.cells[21].source
    exec(code[code.index('v5_probs ='):code.index('assert np.isfinite')],ns)
    a=style_scores(models,x[30:35],base,vectors,groups)
    b=scores_v7(models,None,x[30:35],base,cluster_v7(texts))
    np.testing.assert_allclose(ns['combined'],(a+b)/2)


def test_no_data_in_team_package():
    path=ROOT/'local/G10_team_colab.zip'
    if not path.exists():
        pytest.skip('Rebuild the optional archive with build_team.py')
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==7
        for name in z.namelist():
            assert name.endswith(('.ipynb','.md'))
            assert z.read(name)==(TEAM/name).read_bytes()
            if name.endswith('.ipynb'):
                b=nbformat.reads(z.read(name).decode(),4)
                nbformat.validate(b)
                assert all(not c.outputs for c in b.cells if c.cell_type=='code')
