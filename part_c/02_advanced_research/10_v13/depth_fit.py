from agreements import *
from scipy.linalg import solve
from sklearn.metrics import roc_auc_score
def standard(x,train):
 from threadpoolctl import threadpool_limits
 mu=x[train].mean(0);sd=x[train].std(0).clip(1e-7)
 return np.clip((x-mu)/sd,-5,5)/np.sqrt(x.shape[1]),mu,sd
def train():
 ds.init();d=np.load(P/'depth.npz');ids=d['ids'];x=d['x'];panels=d['pairs']
 assert list(ids[:len(ds.ids)])==list(ds.ids);src,i,j=panels.T
 assert np.unique(np.r_[i,j]).size==2*len(i)
 n=len(ds.y);bound=i.min();outputs=dict(ids=ids[:bound],labels=ds.l);code={};held=[]
 for view,idx in [('levels',[0,2,4]),('trend',[1,3,5])]:
    X=x[:,idx].astype('f').reshape(len(x),-1)
    # Folds use only training means, variances and targets. Nonlinear kernel isn't required on-device.
    Y=np.eye(18,dtype='f')[ds.y]
    z=np.zeros((bound,18));report=[]
    for f in range(6):
        t=np.flatnonzero(ds.fold!=f);v=np.flatnonzero(ds.fold==f) if f<5 else np.arange(n,bound)
        xp,mu,sd=standard(X[:bound],t);xt=xp[t]
        K=xt@xt.T;w=xt.T@solve(K+.2*np.eye(len(t),dtype='f'),Y[t]-1/18,assume_a='pos')
        z[v]=(xp[v]@w)*10
    outputs[view]=z;code.update({view+'_mu':mu,view+'_sd':sd,view+'_W':w})
    print(view,'oof',(z[:n].argmax(1)==ds.y).mean())
    # 2-class matched rank. Leave each full source out and report paired discrimination.
    def fit_pair(m):
        train=np.r_[i[m],j[m]];xp,mu,sd=standard(X,train)
        diff=xp[j[m]]-xp[i[m]];g=src[m];wt=np.sqrt(len(g)/len(set(g))/np.bincount(g)[g]).astype('f')
        diff*=wt[:,None]
        kernel=diff@diff.T;w=diff.T@solve(kernel+.5*np.eye(len(g),dtype='f'),wt,assume_a='pos')
        return xp@w,mu,sd,w
    for tt in sorted(set(src)):
        pred,_,_,_=fit_pair(src!=tt);v=src==tt
        held.append([view,tt,v.sum(),(pred[i[v]]<pred[j[v]]).mean(),(np.mean(pred[i[v]]<0)+np.mean(pred[j[v]]>0))*.5])
    pred,mu,sd,w=fit_pair(src>=0)
    outputs['pair'+view]=pred[:bound]*4;code.update({'pair'+view+'_mu':mu,'pair'+view+'_sd':sd,'pair'+view+'_W':w})
    print(view,'pair',balanced_accuracy_score(ds.l[ds.y][np.isin(ds.l[ds.y],F)]==F[1],pred[:n][np.isin(ds.l[ds.y],F)]>0))
    np.savez(P/(view+'-checkpoint.npz'),**outputs,**code)
 save('depth-transfer',held,'mode source_id pairs pair_accuracy BA')
 np.savez(P/'depth-fit.npz',**outputs,**code)
def dense_variants(p,l,ix,z):
 out={}
 for mode in ['levels','trend']:
    a=z[mode][ix][:,[list(ds.l).index(k) for k in l]]
    out[mode]=softmax(log(p)+.20*a.clip(-4,4),1)
    v=z['pair'+mode][ix];out['pair'+mode]=modify(p,l,F,np.c_[-v/2,v/2])
 return out
def check():
 ds.init();a=np.load(P/'depth-fit.npz');d={k:a[k] for k in ['ids','levels','trend','pairlevels','pairtrend']}
 rec=[];stats=[]
 for name,p,g,l,ids,y,t,m in extdata():
    ix=pd.Index(d['ids']).get_indexer(ids);assert ix.min()>=0
    for key,q in dense_variants(p,l,ix,d).items():
        for stage,hg in [('pre',np.full(len(g),-1)),('final',g)]:
            before=fusion.blend_batch(p,hg);after=fusion.blend_batch(q,hg)
            for part,use in m.items():rec.append([name,key,stage,part,*metrics(before[use],after[use],y[use],t[use])])
 r=save('depth',rec,'data key stage part '+met);print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 def test(tag,ix,b,z,base):return dense_variants(base,ds.l,ix,d)
 replay('deep13',test,['levels','trend','pairlevels','pairtrend'])
if __name__=='__main__':
 if not (P/'depth-fit.npz').exists():train()
 check()
