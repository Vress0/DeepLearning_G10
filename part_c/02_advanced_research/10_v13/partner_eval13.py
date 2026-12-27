"""Measure prefix conditioning and the public marginal correction independently on frozen inputs."""
from common13 import *
from agreements import extdata
from counter_eval13 import merge
import sys
root=P/'partner'
def blend(p,extra,l,active,prior,normalize):
    raw=softmax(.55*log(p)+.45*log(extra),1)
    if normalize:
        q=raw.copy();target=.65*q.mean(0)+.35*prior
        for _ in range(100):
            q*=len(q)*target/q.sum(0).clip(1e-12);q/=q.sum(1,keepdims=True)
        raw=softmax(.7*log(raw)+.3*log(q),1)
    # Restore original protected mass after the marginal correction.
    return merge(p,l,log(raw),active,share=1.)
def run(split):
    r=np.load(root/(split+'.npz'));l=r['labels'];mask=r['partner']>=0
    train=pd.read_csv(D/'assets/name-that-llm/train.csv');tally=train.model.value_counts().loc[l].values+1
    assert tally.sum()==2699+18
    prior=tally/tally.sum();rows=[];trace={};cl=[]
    def batch(ix,g,base,guard):
        active=mask[ix];extra=r['p'][ix]
        v={'base':base,'guard':guard}
        for key,x in [('base',base),('guard',guard)]:
            for normalized in (False,True):
                out=blend(x,extra,l,active,prior,normalized)
                assert np.array_equal(out[~active],x[~active]) and np.allclose(out.sum(1),1)
                v[key+('_norm' if normalized else '_mix')]=out
            if split=='main':v[key+'_solo']=blend(x,r['solo'][ix],l,active,prior,False)
        return v
    def evaluate(name,scores,m,y,t):
        for a,b in [('base','base_mix'),('base','base_norm'),('guard','guard_mix'),('guard','guard_norm'),('guard_mix','guard_norm')]+([('guard_solo','guard_mix'),('base_solo','base_mix'),('base','guard_mix')] if split=='main' else []):
            for grp,take in m.items():
                x=scores[a][take];z=scores[b][take];truth=y[take]
                rows.append([name,grp,a,b,*metrics(x,z,truth,t[take])])
                if a=='guard' and grp=='all':
                    for j in np.unique(truth):
                        sel=truth==j;old=x[sel].argmax(1)==j;new=z[sel].argmax(1)==j
                        cl.append([name,a,b,l[j],sum(sel),sum(new&~old),sum(old&~new)])
    if split=='main':
        orig=np.load(P/'bc/group-scores.npz');order=np.load(P/'bc/labels.npz')['ids'];start=0
        for name,x,g,labels,ids,y,t,m in extdata():
            ix=slice(start,start+len(g));start+=len(g)
            assert np.array_equal(l,labels) and np.array_equal(ids,order[ix]) and np.array_equal(mask[ix],g>=0)
            v=batch(ix,g,x,orig[name+'protectpre'])
            final={key:fusion.blend_batch(z,g) for key,z in v.items()}
            np.testing.assert_allclose(final['guard'],orig[name+'protectfinal'],atol=1e-7)
            for k,z in final.items():trace[name+k]=z
            evaluate(name,final,m,y,t)
            for part,mk in m.items():rows.append([name,part,'solo_raw','pair_raw',*metrics(r['solo'][ix][mk],r['p'][ix][mk],y[mk],t[mk])])
    else:
        frame=pd.read_parquet(P/'reader-external.parquet');g=np.load(P/'reader-transfer.npz')['g']
        b=np.load(P/'bc/counter-transfer.npz');c=np.load(P/'six-transfer/result.npz')
        def align(bundle,key):
            idx=pd.Index(bundle['labels']).get_indexer(l)
            assert sorted(idx)==list(range(18)) and np.array_equal(bundle['labels'][idx],l)
            a=bundle[key][:,idx]
            assert np.array_equal(a[:,np.argsort(idx)],bundle[key])
            return a
        base=align(b,'4B');control=align(c,'two4')
        y=frame.model.map(list(l).index).values
        for ix in frame.groupby('batch').indices.values():
            v=batch(ix,g[ix],base[ix],control[ix])
            for key,z in v.items():
                if key not in trace:trace[key]=np.zeros((len(y),18))
                trace[key][ix]=fusion.blend_batch(z,g[ix])
        common=set.intersection(*[set(v.model) for _,v in frame.groupby('source')])
        for source,ix in frame.groupby('source').indices.items():
            evaluate(source,{k:z[ix] for k,z in trace.items()},{'all':np.ones(len(ix),bool),'shared':np.isin(l[y[ix]],list(common))},y[ix],frame.topic.values[ix])
        for row in pd.read_csv(O/'six-transfer.csv').query("control=='two4' and method=='equal6'").itertuples():
            computed=next(v[7] for v in rows if v[:4]==[row.source,'all','guard','guard_mix'])
            assert abs(computed-row.base)<1.e-8
    np.savez_compressed(root/(split+'-replay.npz'),labels=l,**trace)
    save('partner-'+split+'-classes',cl,'batch control method label n fixed hurt')
    print(save('partner-'+split,rows,'batch part control method '+met).query("part in ['all','unseen','shared']").round(4).to_string(index=False))
if __name__=='__main__':run(sys.argv[1])
