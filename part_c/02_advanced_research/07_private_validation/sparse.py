"""Fixed-size 30-row panels. Measure actual V9 + LoRA against a two-way blend."""
import numpy as np,pandas as pd,time
import study as s
from study import record,log,v9_evidence,fit_v9_views,transform_v9
from round2 import cached
from v9_study import matched_batches,cached_scores,votes,fit_style,v9_match
def run():
    s.setup()
    if all((s.O/f'K{k}c.npz').exists() for k in [1,2,3,6]):return
    ids,labels,p3,margins,x=cached_scores('v5')
    assert ids.equals(pd.Index(s.data.id)) and np.array_equal(labels,s.labels)
    base=votes(p3,margins)['blend'];a=cached('N06');q=cached('C02')
    sizes=[1,2,3,6]
    store={k:[np.zeros_like(a),np.zeros_like(a)] for k in sizes}
    start=time.monotonic()
    for t,v in s.split:
        model=fit_style(x[t],s.data.model.to_numpy()[t],s.groups[t],s.labels)
        w,_=transform_v9(fit_v9_views(s.txt[t],s.groups[t],False),s.txt[v])
        inverse=np.full(len(s.y),-1);inverse[v]=np.arange(len(v))
        def predict(r):
            first,inv,_,g=v9_evidence(s.txt[r],w[inverse[r]],None,None,18)
            word=v9_match(model,x[r],base[r],first,inv,g)
            return .8*word+.2*q[r],s.adjust(log(a[r]),g[inv],'strict')
        c,n=predict(v)
        np.testing.assert_allclose(c,cached('C00')[v],atol=1e-5)
        np.testing.assert_allclose(n,cached('D20')[v],atol=1e-5)
        for k in sizes:
            count=np.zeros(len(s.y),int)
            for idx in matched_batches(s.data.iloc[v],k,42):
                assert set(idx)<=set(v)
                store[k][0][idx],store[k][1][idx]=predict(idx)
                count[idx]+=1
            assert (count[v]==1).all()
    elapsed=time.monotonic()-start
    for k,(c,n) in store.items():
        key='K'+str(k)
        for j,name,p in [('a','V9 + LoRA',c),('b','N06 matched',n),('c','D23 blend',(c+n)/2)]:
            record(key+j,name+' k='+str(k),lambda:p,'C03' if j=='a' else key+'a','G10 30-row panel',params='seed=42 shared cost',cost=elapsed)
if __name__=='__main__':run()
