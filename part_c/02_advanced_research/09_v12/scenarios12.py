from livepb import *
from sampling import MODES,blinded
import metrics
def setup():
 s.setup();views=[];gates=[]
 for k,(t,v) in enumerate(s.split):
    model=fusion.encoder(s.txt[t]);views.append(model(s.txt));gates.append(fusion.confidence(views[-1][t],s.groups[t]))
 lookup=dict(zip(s.txt,s.idx))
 def process(batch,fold):
    assert list(batch)==['id','text']
    idx=np.array([lookup[t] for t in batch.text])
    g=fusion.predict_clusters(views[fold][idx],batch.text.values,gates[fold])
    return idx,np.where(g>=0,g+fold*10000,-1)
 return process
def recheck():
 dest=P/'layout';dest.mkdir(exist_ok=True)
 if (dest/'absent29.npz').exists() and len(list(dest.glob('*.npz')))==240:return
 process=setup();rng=np.random.default_rng(115)
 for scenario in MODES:
    for rep in range(30):
        with np.load(OLD/'panels'/f'{scenario}{rep}.npz') as panel:
            order=panel['ix'];batches=[];groups=[];times=[]
            for k in range(5):
                tick=time.time();ix=order[s.fold[order]==k];i,g=process(blinded(ix,s.txt,rng),k)
                assert np.array_equal(ix,i)
                times.append(time.time()-tick);batches.append(i);groups.append(g)
            np.savez(dest/f'{scenario}{rep}.npz',ix=np.concatenate(batches),group=np.concatenate(groups),times=times,retry=panel['retry'],seed=panel['seed'])
    print('layout',scenario)
def panels():
 recheck();s.setup()
 z=np.load(P/'livepb.npz');hd=np.load(OLD/'live_pair_oof.npz');ll=pd.DataFrame(z['ll'],index=z['ids'],columns=z['labels']).reindex(s.data.id).values
 data=proxy();pan=P/'panels';pan.mkdir(exist_ok=True)
 sources=['calD','e11','six','27Bproxy'];reps={}
 for key in sources:
    raw=data[key];q=fusion.queue(raw,s.labels);sel=np.isin(s.idx,q)&np.isfinite(ll[:,0])
    base=fusion.specialist(raw,s.labels,q,hd['z'][q])
    reps[key]=raw,base,sel
 contrasts=[]
 for k in sources:
    contrasts.extend([(k,k+'A'),(k,k+'E'),(k+'g',k+'Ag'),(k+'raw',k+'g'),(k+'raw',k+'b'),(k+'g',k),(k+'b',k)])
 for scenario in MODES:
    ref=np.load(OLD/f'actual-combined-{scenario}.npz');p0=ref['pred'];names=list(ref['names']);cursor=0
    for rep in range(30):
        d=np.load(P/'layout'/f'{scenario}{rep}.npz');ix,g=d['ix'],d['group']
        sl=slice(cursor,cursor+len(ix));cursor+=len(ix);assert np.array_equal(ix,ref['idx'][sl])
        methods={}
        for k,(p,b,u) in reps.items():
            r=p[ix];base=b[ix];a=base.copy();e=base.copy()
            for fold in range(5):
                rows=np.flatnonzero(s.fold[ix]==fold);sel=np.flatnonzero(u[ix[rows]])
                at=rows[sel];val=ll[ix[at]]
                for ans,params in [(a,(.55,1.2)),(e,(.60,.72))]:
                    ans[at]=hybrid(r[rows],s.labels,sel,val,*params)[sel]
            methods.update({k+'raw':r,k+'g':base,k+'b':fusion.blend_batch(r,g),k:fusion.blend_batch(base,g),k+'Ag':a,k+'A':fusion.blend_batch(a,g),k+'E':fusion.blend_batch(e,g)})
            if k in names:
                for m,n in [('raw',0),('g',2),('b',3),('',4)]:
                    assert np.array_equal(methods[k+m].argmax(1),p0[sl,names.index(k),n]),(scenario,k,m,rep)
        np.savez(pan/f'{scenario}{rep}.npz',ix=ix,pred=np.stack([v.argmax(1) for v in methods.values()],1).astype('u1'),names=list(methods),group=g,accepted=g>=0,seed=d['seed'],times=d['times'],retry=d['retry'])
    print('panels',scenario)
 metrics.P=P;metrics.O=O;metrics.compare('panels','v12_',contrasts=contrasts)
if __name__=='__main__':panels()
