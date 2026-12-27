from scenarios12 import *
from links12 import *
def test():
    s.setup()
    models=[]
    for k,(t,v) in enumerate(s.split):
        head,vec=affinity_fit(s.txt[t],s.groups[t])
        mats=vec(s.txt[v]);mapping={s.txt[i]:j for j,i in enumerate(v)}
        models.append((head,mats,mapping));print(k,head.coef_,head.intercept_)
    rng=np.random.default_rng(1183)
    def group(frame,k):
        assert list(frame)==['id','text']
        h,x,m=models[k];j=[m[v] for v in frame.text]
        g=affinity_test(h,[a[j] for a in x],frame.text)
        return np.where(g>=0,g+10000*k,-1)
    folder=P/'topic12';folder.mkdir(exist_ok=True)
    control=np.load(P/'hybrids.npz')
    keys=['calD','e11','27Bproxy','six']
    contrasts=[(key,key+'New') for key in keys]+[(key,key+'Mix') for key in keys]
    for mode in MODES:
        for j in range(30):
            src=np.load(P/'layout'/f'{mode}{j}.npz')
            ix=src['ix'];old=src['group'];tick=time.time()
            groups=[group(blinded(ix[s.fold[ix]==k],s.txt,rng),k) for k in range(5)]
            g=np.concatenate(groups)
            out={}
            for key in keys:
                z=control[key+'A'][ix];a=fusion.blend_batch(z,old);b=fusion.blend_batch(z,g)
                out[key]=a;out[key+'New']=b;out[key+'Mix']=.5*a+.5*b
            np.savez(folder/f'{mode}{j}.npz',ix=ix,group=g,accepted=g>=0,seed=src['seed'],retry=src['retry'],times=[time.time()-tick],names=list(out),pred=np.stack([a.argmax(1) for a in out.values()],1).astype('u1'))
        print(mode)
    metrics.P=P;metrics.O=O;metrics.compare('topic12','linked_',contrasts=contrasts)
    ext,_,e=frames()
    head,vec=affinity_fit(s.txt,s.groups)
    gt=affinity_test(head,vec(ext.text),ext.text)
    a=e['post'];b=fusion.blend_batch(a,gt)
    print('external',measure(e['final'],b,e['y'],e['groups']))
    (O/'topics_external.json').write_text(json.dumps(dict(covered=int((gt>=0).sum()),comparison=list(map(float,measure(e['final'],b,e['y'],e['groups']))))))
if __name__=='__main__':test()
