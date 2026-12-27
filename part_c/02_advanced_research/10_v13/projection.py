from agreements import *
from scipy.sparse.linalg import cg,LinearOperator
from sklearn.metrics import roc_auc_score
def fit():
 ds.init();d=np.load(P/'depth.npz');x=d['x'];i0,i,j=d['pairs'].T;oldfit=np.load(P/'depth-fit.npz')
 bound=i.min();out=dict(ids=d['ids'][:bound]);report=[]
 for key,idx in [('levels',[0,2,4]),('trend',[1,3,5])]:
    X=x[:,idx].astype('f').reshape(len(x),-1);n=X.shape[1]
    z=np.clip((X-oldfit['pair'+key+'_mu'])/oldfit['pair'+key+'_sd'],-5,5)/np.sqrt(n)
    # A large matched signal may simply be a prompt effect on singletons.
    # Penalise score of the midpoint in addition to fitting the ordered difference.
    w=np.sqrt(len(i)/3/np.bincount(i0)[i0]).astype('f')
    dif=(z[j]-z[i])*w[:,None];mid=(z[j]+z[i])*.5*w[:,None]
    for pen in [1.,4.]:
        A=np.vstack([dif,np.sqrt(pen).astype('f')*mid]).astype('f')
        M=LinearOperator((n,n),matvec=lambda a:A.T@(A@a)+.5*a,dtype='f')
        beta,flag=cg(M,dif.T@w,rtol=5e-4,maxiter=300);assert flag==0
        tag=key+str(int(pen));score=z[:bound]@beta*4
        out[tag]=score;out[tag+'coef']=beta
        mask=np.isin(ds.l[ds.y],F);y=(ds.l[ds.y][mask]==F[1]);pred=score[:len(mask)][mask]
        report.append([tag,np.mean((pred>0)==y),roc_auc_score(y,pred),pred.std()])
        print(report[-1])
 np.savez_compressed(P/'project.npz',**out)
 save('projection',report,'key accuracy AUC sd')
def corrected(p,l,v,g,method):
    c=[list(l).index(w) for w in F]
    ids=np.flatnonzero((g>=0)&np.isin(p.argmax(1),c)&(p[:,c].sum(1)>.45))
    delta=np.zeros(len(p))
    if method=='group':
        ii=np.flatnonzero(g>=0);idx=g[ii]
        if len(idx):
            means=np.bincount(idx,weights=v[ii])/np.bincount(idx).clip(1)
            delta[ids]=v[ids]-means[g[ids]]
    elif method=='relative':
        key=g[ids];ii=ids[np.bincount(key)[key]==2]
        ii=ii[np.argsort(g[ii])];a,b=ii[::2],ii[1::2]
        z=(v[a]-v[b])/2
        delta[a]=z;delta[b]=-z
    return modify(p,l,F,np.c_[-delta*.5,delta*.5])
def signals(ids):
    a=np.load(P/'depth-fit.npz');b=np.load(P/'project.npz')
    ix=pd.Index(b['ids']).get_indexer(ids);assert ix.min()>=0 and np.array_equal(a['ids'],b['ids'])
    return {**{k:b[k][ix] for k in ['levels1','trend1','levels4','trend4']},'group':a['pairlevels'][ix],'relative':a['pairlevels'][ix]}
def apply(p,l,g,d):
    return {k:corrected(p,l,v,g,k) if k in ('group','relative') else modify(p,l,F,np.c_[-v/2,v/2]) for k,v in d.items()}
def run():
 ds.init();rows=[]
 for name,p,g,l,ids,y,t,m in extdata():
    for key,q in apply(p,l,g,signals(ids)).items():
        for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
            before=fusion.blend_batch(p,hg);after=fusion.blend_batch(q,hg)
            for part,use in m.items():rows.append([name,key,st,part,*metrics(before[use],after[use],y[use],t[use])])
 r=save('project',rows,'data key stage part '+met);print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 dat=signals(ds.ids)
 def test(tag,ix,b,z,base,g):return apply(base,ds.l,g,{k:v[ix] for k,v in dat.items()})
 replay('project13',test,list(dat),True)
if __name__=='__main__':
 if not (P/'project.npz').exists():fit()
 run()
