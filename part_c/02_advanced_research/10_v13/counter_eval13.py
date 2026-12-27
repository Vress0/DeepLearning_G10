"""Same-observation controls across two readers, plus source-disjoint-from-our-head diagnostics."""
from interaction13 import *
d=P/'bc'
def components(b,labels):
    a=[];flags=[]
    for tag,w,temp in [('q14',.154,1.0122),('phi',.1184,.9482)]:
        ix=pd.Index(b[tag+'_labels']).get_indexer(labels);assert sorted(ix)==list(range(18))
        m=b[tag+'_multi']
        logits=b[tag+'_plain'][:,ix].astype(float)/temp
        centered=b[tag+'_center'][:,ix].astype(float)/temp
        a.append((log_softmax(logits,1),log_softmax(logits+.15*m[:,None]*centered,1),w));flags.append(m)
    def combine(j):return sum(h[j]*h[2] for h in a)/sum(h[2] for h in a)
    return dict(raw=combine(0),both=combine(1),q14=a[0][1],phi=a[1][1],multi=flags[0]&flags[1])
def merge(p,l,logits,mask,share=.70):
    if np.ndim(share)>0:share=np.asarray(share)[:,None]
    new=softmax((1-share)*log(p)+share*logits,1)
    c=[i for i,w in enumerate(l) if w not in ['kimi-k3','glm-5.3','glm-5.3-flash']]
    i=np.ix_(mask&np.isin(p.argmax(1),c),c)
    q=p.copy();q[i]=new[i]*p[i].sum(1,keepdims=True)/new[i].sum(1,keepdims=True).clip(1e-15)
    assert np.isfinite(q).all() and np.allclose(q.sum(1),1)
    return q
def early(tag,maps):
    from counter_mac13 import chunks
    n=len(maps['solo'])+len(maps['full'])
    arrays={'plain':np.full((n,18),np.nan,dtype='f4'),'center':np.full((n,18),np.nan,dtype='f4'),'multi':np.zeros(n,bool)}
    hit=np.zeros(n,int)
    for j,ix in enumerate(chunks(maps['group']),1):
        take=ix<n
        if not take.any():continue
        part,=list(d.glob(f'{tag}-mac-*/part-{j}.npz'))
        data=dict(np.load(part))
        assert int(data['merged'])==(280 if tag=='q14' else 160)
        for key in arrays:arrays[key][ix[take]]=data[key][take]
        hit[ix[take]]+=1
    assert np.all(hit==1)
    arrays['labels']=np.array(json.load(open(d/tag/'meta.json'))['labels'])
    return arrays
def run(primary=False):
    orig=dict(np.load(d/'g10-bc-out.npz'));maps=dict(np.load(d/'countermap.npz'))
    b={}
    for tag,n in [('q14',280),('phi',160)]:
        if primary:a=early(tag,maps)
        else:
            a=dict(np.load(d/(tag+'-counter.npz')))
            assert int(a['merged'])==n and a['digest']==sha(d/'g10-counter.npz')
            assert a['plain'].shape==(len(maps['group']),18)
        assert np.isfinite(a['plain']).all() and np.isfinite(a['center']).all()
        b.update({tag+'_'+k:v for k,v in a.items()})
    ix=maps['solo'];u=maps['full'];n=len(ix);s=n+len(u)
    frozen=np.load(d/'group-scores.npz')
    rows=[];trace={};start=0
    for name,p,g,l,ids,y,t,m in extdata():
        ref=components(orig,l);v=components(b,l)
        assert not v['multi'][:n].any()
        solo=ref['raw'].copy();solo[ix]=v['raw'][:n]
        long={k:z.copy() for k,z in ref.items()}
        for k in long:long[k][u]=v[k][n:s]
        j=slice(start,start+len(ids));start+=len(ids)
        solo=solo[j];r={k:z[j] for k,z in ref.items()};f={k:z[j] for k,z in long.items()}
        active=r['multi'];new=f['multi']
        disagree=(f['q14'].argmax(1)!=f['phi'].argmax(1))&(p.argmax(1)!=f['q14'].argmax(1))&(p.argmax(1)!=f['phi'].argmax(1))
        methods={'K':p,'solo':merge(p,l,solo,active),'joint':merge(p,l,r['raw'],active),'guard':merge(p,l,r['both'],active),'full':merge(p,l,f['both'],new),'full60':merge(p,l,f['both'],new,.60),'peer':merge(p,l,f['both'],np.ones(len(ids),bool),np.where(new,.7,.5)),'disagree':merge(p,l,f['both'],new,np.where(disagree,.525,.7))}
        np.testing.assert_allclose(methods['guard'],frozen[name+'protectpre'],atol=1.e-7)
        for after in [False,True]:
            stage='final' if after else 'pre'
            mat={k:fusion.blend_batch(z,g) if after else z for k,z in methods.items()}
            for k,z in mat.items():trace[name+stage+k]=z
            for left,right in [('K','solo'),('K','joint'),('K','guard'),('solo','joint'),('joint','guard'),('solo','guard'),('guard','full'),('guard','full60'),('full','peer'),('full','disagree')]:
                for part,mask in m.items():
                    rows.append([name,stage,left,right,part,*metrics(mat[left][mask],mat[right][mask],y[mask],t[mask])])
    assert start==5080
    if primary:
        save('counter-preview',rows,'batch stage control method part '+met)
        return
    save('counter',rows,'batch stage control method part '+met)
    np.savez_compressed(d/'counter-scores.npz',**trace)
    labels=old('reference')['labels'];v=components(b,labels)
    x=pd.read_parquet(P/'reader-external.parquet')
    g=np.load(P/'reader-transfer.npz')['g'];r=np.load(P/'reader-transfer-pred.npz')
    y=x.model.map(list(labels).index).values
    assert len(x)==len(v['both'][s:]) and np.array_equal(maps['group'][s:][g>=0],g[g>=0]+1000000)
    new={'4B':r['solo_pre'],'twins':softmax(v['both'][s:],1),'4B_guard':merge(r['solo_pre'],labels,v['both'][s:],v['multi'][s:])}
    scores=[]
    for tag,idx in x.groupby('source').indices.items():
        topic=x.topic.values[idx]
        # All group numbers are unique across batches. Ratios are recomputed within each inferred group.
        for name in ['twins','4B_guard']:
            for stage in ['pre','final']:
                a0,b0=new['4B'][idx],new[name][idx]
                if stage=='final':a0,b0=[fusion.blend_batch(z,g[idx]) for z in [a0,b0]]
                scores.append([tag,stage,'4B',name,*metrics(a0,b0,y[idx],topic)])
    save('counter-transfer',scores,'source stage control method '+met)
    np.savez_compressed(d/'counter-transfer.npz',labels=labels,**new)
if __name__=='__main__':run()
