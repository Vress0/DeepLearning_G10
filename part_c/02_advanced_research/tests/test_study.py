"""Unit checks always run. End-to-end checks require the private study caches."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from inputs import PRIV,PUB,HERE,inputs,align
from curves import scale_train,text_block,ba
from distribution import effects
from evaluate_study import load_predictions
from token_features import token_rows,aggregates
from audit import check_manifest
from replay import cluster
from v8_check import contexts, singletons

integration=pytest.mark.skipif(not (PRIV/'predictions.csv').exists(),reason='Run 05_generalization_analysis/scripts/run.sh for private artifacts')


def test_context_design():
    valid=pd.DataFrame({'prompt_id':np.repeat(np.arange(30),18)[:-1]})
    parts=list(singletons(valid,41))
    assert len(parts)==18
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)),valid.index)
    assert all(valid.prompt_id.iloc[part].is_unique for part in parts)
    samples={name:(ids,score) for name,ids,score in contexts(valid,72)}
    base,keep=samples['copy_0']
    for k in [0,2,4,8]:
        ids,score=samples[f'copy_{k}']
        assert len(ids)==480 and len(set(ids))==30*(16-k)
        np.testing.assert_array_equal(ids[score],base[keep])
    for n in [1,2,3,5,9]:
        ids,score=samples[f'cap_{n}']
        assert (valid.prompt_id.iloc[ids[score]].value_counts()==n).all()


@pytest.mark.skipif(not (PUB/'v8_singletons.csv').exists(),reason='Run v8_check.py for replay outputs')
def test_v8_postmortem():
    scores=pd.read_csv(PUB/'v8_context_runs.csv')
    assert len(scores)==52 and not scores.duplicated(['case','seed']).any()
    np.testing.assert_allclose(scores.delta_pp,100*(scores.V8-scores.V5),atol=1e-7)
    assert scores.query("case=='singleton_all'").n_scored.tolist()==[2699]*5
    expected=pd.read_csv(PUB/'models.csv',index_col='model').pooled
    raw=scores.query("case=='original'").iloc[0]
    for name in ['V5','V7','match','V8']:
        assert raw[name]==pytest.approx(expected[name],abs=1e-8)


def test_train_only_transforms():
    a=np.array([[1,1],[1,3],[2,7],[2,10]],float)
    t,v=np.array([0,1]),np.array([2,3])
    before,h=scale_train(a,t,v)
    a[v]=1e9
    after,_=scale_train(a,t,v)
    np.testing.assert_array_equal(before,after)
    assert before.shape==(2,1) and h.max()<=5
    texts=np.array(['one two','one two three','validation only','validation only'])
    tr,te=text_block(texts,t,v)
    assert tr.shape==(2,3) and te.nnz==0


def test_balanced_effects():
    a=np.array([[1,3],[3,5],[5,7]],float)
    values=np.stack([a,np.ones_like(a)],axis=-1)
    stats=effects(values)
    assert stats['eta_residual'][0]==pytest.approx(0,abs=1e-12)
    assert stats['eta_model'][0]==pytest.approx(3/11)
    assert stats['eta_prompt'][0]==pytest.approx(8/11)
    assert np.isnan(stats['eta_model'][1])


def test_token_math():
    logits=torch.tensor([[0.,1,2],[1,0,1],[1,2,3]])
    target=torch.tensor([1,0,0])
    z=token_rows(logits,target).numpy()
    np.testing.assert_allclose(z[:,0],-np.log(logits.softmax(1).numpy()[np.arange(3),target]))
    np.testing.assert_array_equal(z[:,2],[2,1,3])
    np.testing.assert_array_equal(z[:,3],[1,0,2])
    out=aggregates(np.tile(z,(4,1)))
    assert len(out)==37 and out['top3']==1 and out['nll_median']==pytest.approx(np.median(z[:,0]))
    assert np.isfinite(list(out.values())).all()
    with pytest.raises(ValueError):
        aggregates(z)


def test_align_errors():
    x=pd.DataFrame({'id':['b','a'],'x':[3,8]})
    assert align(x,['a','b']).x.tolist()==[8,3]
    with pytest.raises(ValueError):
        align(x,['a','c'])
    with pytest.raises(ValueError):
        align(pd.concat([x,x]),['a','b'])


def test_group_filter():
    from scipy.sparse import csr_matrix
    x=csr_matrix([[1.,0],[1,0],[0,1]])
    code=cluster(x)
    assert code[0]==code[1]>=0 and code[2]==-1
    assert cluster(x[0:1])[0]==-1
    assert (cluster(csr_matrix(np.ones((19,1))))==-1).all()


@pytest.fixture(scope='module')
def ds():
    return inputs()


@integration
def test_nested_coverage(ds):
    assert check_manifest(ds)==80
    scores=pd.read_csv(PUB/'all_learning_runs.csv')
    assert scores.query('prompts==120').shape[0]==75
    assert scores.query('prompts<120').shape[0]==1125


@integration
def test_fold_probabilities(ds):
    probs,pred=load_predictions(ds)
    result=pd.read_csv(PUB/'models.csv',index_col=0)
    for k in pred.columns:
        assert result.loc[k,'pooled']==pytest.approx(ba(ds.d.model,pred[k]),abs=1e-8)
        for f,g in ds.d.groupby('fold'):
            assert result.loc[k,f'fold_{f}']==pytest.approx(ba(g.model,pred.loc[g.index,k]),abs=1e-8)
    np.testing.assert_allclose(probs['E15'],(probs['E04']+probs['E06']+probs['E12'])/3)
    assert abs(result.loc['V8','mean_ba']-.6356704980842912)<1e-8
    assert set('E%02d'%j for j in range(1,16))<=set(pred)


@integration
def test_replay_and_matrices(ds):
    tab=pd.read_csv(PUB/'stress.csv')
    assert len(tab)==80 and len(tab.drop_duplicates(['case','seed','fold']))==80
    full=tab.loc[tab.case=='full']
    for key in ['V8','H','Rq_match']:
        np.testing.assert_allclose(full[key],full[key+'_fixed_subset'])
        c=pd.read_csv(PUB/f'confusion_{key}_count.csv',index_col=0)
        np.testing.assert_array_equal(c.sum(axis=1),ds.d.model.value_counts().loc[ds.labels])
        normalized=pd.read_csv(PUB/f'confusion_{key}_recall.csv',index_col=0)
        np.testing.assert_allclose(normalized,c.div(c.sum(axis=1),axis=0),atol=1e-9)


@integration
def test_negative_controls():
    report=json.loads((PUB/'audit.json').read_text())
    assert max(report['permuted_ba'].values())<.09
    assert report['curve_records']==1200 and report['nonconstant_style']>0
    assert pd.read_csv(PUB/'token_precision.csv')['corr'].min()>.95
    for path in PUB.glob('*.csv'):
        assert not set(pd.read_csv(path,nrows=0))&{'id','text','prompt_id'}


@integration
def test_charts():
    files=list((HERE/'figures').glob('*.png'))
    assert len(files)==10
    for f in files:
        with Image.open(f) as img:
            assert min(img.info['dpi'])>=299.99
            assert img.size==(3840,2160)
        assert '<svg' in f.with_suffix('.svg').read_text()
