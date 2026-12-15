import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from inputs import PRIV, PUB, digest
from build_v9 import build,TARGET,WORD_TARGET
from v9 import fit_v9_views, predict_v9, v9_partition
from v9_study import matched_batches,rerank,CONTROL
from relative_style import fit_style


@pytest.mark.parametrize('n',CONTROL)
def test_batch_shape(n):
    g=pd.DataFrame({'prompt_id':np.repeat(np.arange(30),18)[:-1]})
    batches=list(matched_batches(g,n,1))
    assert len(batches)==18
    assert sorted(map(len,batches))==[29]+[30]*17
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)),g.index)
    for idx in batches:
        counts=g.prompt_id.iloc[idx].value_counts()
        assert counts.max()==n and counts.min()>=max(1,n-1)


def test_only_split():
    word=csr_matrix(np.array([[1,0],[1,0],[1,0],[0,1.]]))
    char=csr_matrix(np.array([[1,0],[1,0],[0,1],[0,1.]]))
    a,b=v9_partition(word,char,.8,18)
    assert a[0]==a[1]==a[2] and a[3]==-1
    assert b[0]==b[1]>=0 and (b[2:]==-1).all()
    np.testing.assert_array_equal(v9_partition(word,None,None,18)[1],a)


@pytest.mark.parametrize('confirm',[True,False])
def test_order_duplicates_singleton_and_notebook(confirm):
    path=TARGET if confirm else WORD_TARGET
    b=nbformat.read(path,4)
    assert b==build(confirm)
    assert not any(k in b.cells[20].source for k in ('def infer_groups','def cluster_v7','def dual_match'))
    gen=np.random.default_rng(67)
    g=np.repeat(np.arange(10),3)
    y=np.tile(['a','b','c'],10)
    x=gen.normal(size=(30,5))
    model=fit_style(x,y,g,['a','b','c'])
    views=fit_v9_views([f'food peach {i} dish' for i in range(30)],g,confirm)
    stats=views[0].idf_.copy()
    text=np.array(['blue boat','blue boat sails','river rock','different'])
    data=gen.normal(size=(4,5))
    base=gen.normal(size=(4,3))
    def run(idx,grouped=True):
        return predict_v9(model,data[idx],base[idx],text[idx],views,grouped)
    ref=run([0,1,2,3])
    idx=[2,2,3,1,0,0]
    np.testing.assert_allclose(run(idx),ref[idx])
    np.testing.assert_allclose(run([1]),run([1],False))
    np.testing.assert_allclose(ref.sum(1),1)
    np.testing.assert_array_equal(stats,views[0].idf_)
    with pytest.raises(ValueError):
        fit_v9_views(['two words'],['only'],confirm)


def test_family_gate():
    p=np.array([[.55,.42,.03],[.51,.19,.3]])
    q=rerank(p,np.array(['a','a','b']),np.array([[.10,.9,1],[.10,.9,1]]))
    np.testing.assert_allclose(q.sum(1),1)
    assert q[0].argmax()==1 and q[0,2]==p[0,2]
    np.testing.assert_array_equal(q[1],p[1])


@pytest.mark.skipif(not (PRIV/'v9_oof.npz').exists(),reason='run run_v9.sh first')
def test_replays():
    v=pd.read_csv(PUB/'v9_verification.csv')
    assert len(v)==10 and (v.match==v.rows).all()
    for k,file in [('v9',TARGET),('v9word',WORD_TARGET)]:
        rows=v[v.version==k]
        assert rows.rows.sum()==2699 and set(rows.notebook_sha256)=={digest(file)}
    s=pd.read_csv(PUB/'v9_runs.csv')
    assert len(s)==56 and not s.duplicated(['case','seed']).any()
    assert (s.accepted<=s.word_group+1e-9).all()
    assert (s.wrong_group<=s.wrong_word+1e-9).all()
    assert s.loc[s.case.str.startswith('fixed_'),'Row'].std()<1e-9
    with np.load(PRIV/'v9_oof.npz') as predictions:
        for k in ['V5','match','V8','Word','V9','V9_family']:
            p=predictions[k]
            assert p.shape==(2699,18) and np.isfinite(p).all() and p.min()>=0
            np.testing.assert_allclose(p.sum(axis=1),1)
