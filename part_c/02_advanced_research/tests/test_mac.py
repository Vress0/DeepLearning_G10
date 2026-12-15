"""Validate split isolation, GPU inputs and the local CPU ablations on tiny data."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
import torch

from evaluate_mac import compare_batch
from mac_roberta import batches, check_oof, lr_scale, pool, split
from mac_style import fit_cpu, rank_features, score_cpu
from paired_words import paired_weights
from relative_style import fit_style, content_vectors, style_scores
from joint import infer_groups


def test_gpu_batch_assignment_no_padding_or_order_effects():
    tokens = [[0]+[3]*n+[2] for n in (45,135,225,301,320,380,460)]
    ids = np.array([6,4,2,0,5,1])
    seen = []
    for idx,x,mask in batches(tokens,ids,1,np.random.default_rng(5)):
        for i,row in enumerate(idx):
            assert x[i,mask[i]].tolist()==tokens[row]
            assert (x[i,~mask[i]]==1).all()
            seen.append(row)
    assert sorted(seen)==sorted(ids.tolist())
    with pytest.raises(ValueError):
        list(batches([[0]*513],np.array([0]),1))


def test_pool_ignores_special_tokens_and_padding():
    mask = torch.tensor([[True,True,True,True,False],[True]*5])
    h = torch.tensor([[10.,1.,3.,12.,99.],[23.,1.,4.,7.,26.]])[...,None].requires_grad_()
    out = pool(h,mask)
    np.testing.assert_allclose(out.detach().numpy(),[[2.,1.],[4.,np.sqrt(6)]],atol=1e-6)
    out.sum().backward()
    assert torch.isfinite(h.grad).all()
    assert (h.grad[0,[0,3,4]]==0).all()


def test_lr_warmup_and_decay():
    curve = [lr_scale(i,100) for i in range(1,101)]
    assert max(curve)==1. and curve[-1]==pytest.approx(.1)
    assert np.all(np.diff(curve[:8])>0) and np.all(np.diff(curve[7:])<0)


def test_split_and_cache_guard():
    d = pd.DataFrame(dict(id=list('abcd'),model=['A','B']*2,prompt_id=[1,1,2,2],fold=[0,0,1,1]))
    labels = np.array(['A','B'])
    record = dict(ids=np.array(['a','b']),labels=labels,fold=0,key='k',logits=np.zeros((2,2)))
    check_oof(record,0,d,labels,'k')
    for k,value in dict(ids=['b','a'],labels=['B','A'],key='stale',fold=1,
                        logits=np.full((2,2),np.nan)).items():
        with pytest.raises(ValueError):
            check_oof({**record,k:value},0,d,labels,'k')
    d.loc[2,'prompt_id']=1
    with pytest.raises(ValueError):
        split(d,0)


def test_prompt_rank_and_unassigned_fallback():
    x = np.array([[2.],[4.],[4.],[1.]])
    r = rank_features(x,[0,0,0,1])
    np.testing.assert_allclose(r[:,-1],[-.2,.1,.1,0])
    fallback = np.full((4,3),2.)
    a,b = score_cpu((None,)*3,x,np.full(4,-1),fallback)
    np.testing.assert_equal(a,fallback)
    np.testing.assert_equal(b,fallback)


def test_cpu_and_gpu_compare_match_baseline():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(36,6))
    labels = ['c','b','a']
    args = x[:30],np.tile(labels,10),np.repeat(np.arange(10),3),labels
    models = fit_style(*args)
    cpu = fit_cpu(*args,trees=8)
    base,gpu = rng.normal(size=(2,6,3))
    texts = ['cool morning','morning cool','hot afternoon','afternoon hot','sunshine','river']
    out = compare_batch(models,x[-6:],base,texts,cpu,gpu)
    expected = style_scores(models,x[-6:],base,content_vectors(texts),infer_groups(texts))
    np.testing.assert_allclose(out['V5'],expected)
    for k,p in out.items():
        if k!='RoBERTa':
            np.testing.assert_allclose(p.sum(1),1)
            assert np.isfinite(p).all()
    with pytest.raises(ValueError):
        compare_batch(models,x[-6:],base,texts,cpu,gpu[:-1])


def test_paired_profiles_condition_on_prompt_and_length():
    # Both authors use identical token proportions within each topic, unequal lengths.
    x = csr_matrix([[3,0],[1,0],[0,2],[0,5]],dtype=np.float32)
    groups = ['t1','t1','t2','t2']
    names = ['a','b','a','b']
    weights = paired_weights(x,names,groups,['b','a'])
    np.testing.assert_allclose(weights,0,atol=1e-6)
    x = csr_matrix([[2,0],[0,2]],dtype=np.float32)
    weights = paired_weights(x,names[:2],groups[:2],['b','a'])
    np.testing.assert_allclose(weights,np.log([[.5,1.5],[1.5,.5]]),atol=1e-6)


def test_matching_allows_repeats_and_is_equivariant():
    from scipy.special import softmax
    from matching import match_probabilities
    z = np.array([[2.,1.,.4],[2.,0.,0.],[1.,2.,0.],[0.,1.,1.],[0.,1.,0.]])
    groups = np.array([0,0,0,-1,-1])
    p = match_probabilities(z,groups)
    independent = softmax(z*2.5,axis=1)
    np.testing.assert_allclose(p.sum(1),1.)
    assert (p>0).all() and p[0,0]<independent[0,0]
    np.testing.assert_allclose(p[3:],independent[3:])
    order = np.array([2,0,4,1,3])
    np.testing.assert_allclose(match_probabilities(z[order],groups[order]),p[order])
    np.testing.assert_allclose(match_probabilities(z,groups,exempt=1.),independent)
    np.testing.assert_allclose(match_probabilities(z,np.zeros(len(z))),independent)
    same = match_probabilities(np.array([[10.,0.],[10.,0.]]),[0,0])
    assert list(same.argmax(1))==[0,0]
    with pytest.raises(ValueError):
        match_probabilities(z,groups,exempt=0.)


def test_v8_artifact_runs_and_agrees_with_evaluation():
    import nbformat
    from build_v8 import build, ROOT
    from matching import dual_match
    book = nbformat.read(ROOT/'06_kaggle_submission/notebooks/g10_v8_matching.ipynb',4)
    assert book==build()
    scope = {}
    for i in (19,20):
        exec(book.cells[i].source,scope)
    rng = np.random.default_rng(818)
    x = rng.normal(size=(36,6))
    labels = ['b','a','c']
    models = fit_style(x[:30],np.tile(labels,10),np.repeat(np.arange(10),3),labels)
    base = rng.normal(size=(6,3))
    texts = ['red apple','red apple tree','blue boat','blue boat lake','paper','cup']
    scope.update(models_v5=models,features_v5=x,n_tr=30,n_te=6,texts=texts,
                 MODEL_ORDER=labels,NET_ATTEMPTS=[])
    src = book.cells[21].source
    code = src[src.index('combined = dual_match'):src.index('pred = decode_labels')]
    for grouped in (True,False):
        scope.update(USE_GROUPS=grouped,combined=base.copy())
        exec(code,scope)
        expected = dual_match(models,x[30:],base,texts,grouped)
        np.testing.assert_allclose(scope['combined'],expected)
        if grouped:
            np.testing.assert_allclose(compare_batch(models,x[30:],base,texts)['V8'],expected)


def test_typography_retains_original_marks():
    from typography import typography
    result = typography(["They’re here — now.","They're here—now.",''])
    np.testing.assert_equal(result[:,:4],[[1,1,1,0],[1,0,0,1],[0,0,0,0]])
    assert np.isfinite(result).all() and typography([]).shape==(0,29)
