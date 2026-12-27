"""Nested text-only proxies. No published adapters used in fold estimates."""
import hashlib, time, json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
from sklearn.metrics import confusion_matrix
import study as s
from round2 import cached
P=Path('private');O=Path('results')
def log(a):return np.log(np.clip(a,1e-14,1))
def center(a):return a-a.mean(-1,keepdims=True)
def score(y,p):
    return np.average(y==p.argmax(1),weights=1/np.bincount(y)[y])
def fit(x,y,c=.012):
    scale=StandardScaler().fit(x)
    lr=LogisticRegression(C=c,max_iter=1500,tol=.0002).fit(scale.transform(x),y)
    return dict(mu=scale.mean_,sd=scale.scale_,w=lr.coef_,b=lr.intercept_,y=lr.classes_)
def apply(m,x):
    return (x-m['mu'])/m['sd']@m['w'].T+m['b']
def weights(x,y,lam=.012):
    x=center(x)
    def obj(w):
        z=(x*w[None,:,None]).sum(1)
        nll=-log_softmax(z,1)[np.arange(len(y)),y].mean()
        grad=softmax(z,1)-np.eye(18)[y]
        return nll+lam*w@w, (grad[:,None,:]*x).sum((0,2))/len(y)+2*lam*w
    r=minimize(obj,np.ones(x.shape[1])*.25,jac=True,bounds=[(0,4)]*x.shape[1],method='L-BFGS-B')
    assert r.success
    return r.x
def folds(which):
    if not which:return s.split
    groups=np.random.default_rng(which).permutation(np.unique(s.groups))
    return [(s.idx[~np.isin(s.groups,g)],s.idx[np.isin(s.groups,g)]) for g in np.array_split(groups,5)]
def sources():
    def pooled(name):
        with np.load(next(s.P.glob(name+'-*.npz'))) as f:
            assert np.array_equal(f['ids'],s.data.id)
            return f['z'][:,[0,2]].reshape(len(s.y),-1)
    with np.load(P/'transfer.npz') as d:
        assert np.array_equal(d['ids'],s.data.id)
        ext=np.hstack([d['word'],d['char']])
    old=np.hstack([log(cached(k)) for k in ('X00','X04')])
    g=pd.read_parquet(next(P.glob('data/*-code/pb_train_int4_d9.parquet')))
    assert g.id.is_unique and set(g.id)==set(s.data.id)
    glm=g.set_index('id').loc[s.data.id].filter(regex='^glm53:')
    glm=glm.drop(columns=['glm53:'+v for v in ['top5','top20','rank_ge100','bpc','tok_per_char']])
    assert np.isfinite(glm.values).all()
    d=np.load(next(s.P.glob('D_rebuilt/*/matrix.npy')))
    x=[ext,pooled('ModernBERT-base'),pooled('roberta-base'),d,old,glm.values]
    return x,glm.columns.tolist()
def groups(labels):
    return {k:np.array([list(labels).index(n) for n in names]) for k,names in {
        'GLM':['glm-5.3','glm-5.3-flash','claude-fable-5'],
        'Gemini':['gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash'],
        'GPT':['gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra'],
        'Opus':['claude-opus-4-6','claude-opus-4-8','claude-opus-5']}.items()}
def gate(p,cols,minmass=.30):
    return (p[:,cols].sum(1)>=minmass)&(p.max(1)<.94)&(np.sort(p[:,cols],1)[:,-2]>.015)
def rerank(p,cols,idx,z,factor):
    q=p.copy();sub=p[np.ix_(idx,cols)]
    q[np.ix_(idx,cols)]=softmax(log(sub)+factor*center(z),1)*sub.sum(1,keepdims=True)
    return q
def select(p,y,z,c):
    choices=[]
    for mass in [.20,.45,.65]:
        a=gate(p,c,mass)
        for w in [0,.25,.50,.75,1.]:
            q=rerank(p,c,a,z[a][:,c],w)
            choices.append((score(y,q)-.002*a.mean()-.0002*w,mass,w))
    return max(choices)[1:]
def train(seed=0):
    path=P/('folds'+str(seed));path.mkdir(exist_ok=True)
    X,cols=sources()
    cuts=folds(seed);outer=np.empty_like(s.fold)
    allp={};stats=[];measure=[]
    for k,(t,v) in enumerate(cuts):
        assert not set(s.groups[t])&set(s.groups[v])
        outer[v]=k
        file=path/('fits'+str(k)+'.npz')
        if not file.is_file():
            start=time.time()
            A=np.empty((len(t),len(X),18));B=np.empty((len(v),len(X),18))
            ix=np.zeros(len(t))
            coeff={}
            for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
                assert not set(s.groups[t[a]])&set(s.groups[t[b]])
                ix[b]+=1
                for j,x in enumerate(X):
                    A[b,j]=apply(fit(x[t[a]],s.y[t[a]],.05 if j in (0,3,4,5) else .0025),x[t[b]])
            assert (ix==1).all()
            for j,x in enumerate(X):
                m=fit(x[t],s.y[t],.05 if j in (0,3,4,5) else .0025)
                B[:,j]=apply(m,x[v])
                coeff.update({str(j)+key:val for key,val in m.items()})
            np.savez(file,A=A,B=B,t=t,v=v,duration=time.time()-start,**coeff)
        u=np.load(file)
        A,B=u['A'],u['B'];assert np.array_equal(t,u['t']) and np.array_equal(v,u['v'])
        y=s.y[t]
        def pred(z,w):return softmax((z[:,:len(w)]*np.array(w)[None,:,None]).sum(1),1)
        def put(key,p):
            assert p.shape==(len(v),18) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
            if key not in allp:allp[key]=np.zeros((len(s.y),18))
            allp[key][v]=p
        init=[1,.25,.15]
        raw=pred(B,init);put('A',raw)
        put('fixedD',pred(B,[*.8*np.array(init),.28]))
        put('mix20',.8*raw+.2*softmax(B[:,3],1))
        put('D',softmax(B[:,3],1))
        put('mean',softmax(B[:,:3],2).mean(1))
        put('std',softmax((center(B[:,:3])/B[:,:3].std(-1,keepdims=True).clip(.01)).mean(1),1))
        cal=weights(A[:,:3],y);both=weights(A[:,:4],y)
        put('cal',pred(B,cal))
        inner=pred(A,both);base=pred(B,both);put('calD',base)
        for name,j in [('old',[4,1,2,3]),('noExt',[1,2,3]),('noModern',[0,2,3]),('noRoberta',[0,1,3]),('withGLM',[0,1,2,3,5])]:
            put(name,pred(B[:,j],weights(A[:,j],y)))
        # Cross-fitted teacher sees only outer training. Student predicts its centered
        # scores with external text classifiers and frozen DeBERTa.
        xx=np.column_stack([X[0],X[3]])
        sc=StandardScaler().fit(xx[t])
        teacher=center(A[:,5])
        student=Ridge(alpha=900).fit(sc.transform(xx[t]),teacher).predict(sc.transform(xx[v]))
        put('distill',softmax(log(base)+.25*student,1))
        cm=confusion_matrix(y,inner.argmax(1),labels=range(18))
        q=base.copy()
        cum=base.copy()
        for family,c in groups(s.labels).items():
            potential=np.sum((cm[np.ix_(c,c)].sum(1)-cm.diagonal()[c])/cm.sum(1)[c])/18
            threshold,w=select(inner,y,A[:,5],c)
            active=gate(base,c,threshold)
            after=rerank(base,c,active,B[active,5][:,c],w)
            cum=rerank(cum,c,active,B[active,5][:,c],w)
            put('expert'+family,after)
            if family=='GLM':q=after
            mask=np.isin(s.y[v],c)&np.isin(base.argmax(1),c)&(s.y[v]!=base.argmax(1))
            measure.append(dict(seed=seed,fold=k,group=family,upper_pp=100*potential,threshold=threshold,w=w,active=active.sum(),missed_gate=(mask&~active).sum(),missed_after=(mask&(after.argmax(1)!=s.y[v])).sum(),fixed=((base.argmax(1)!=s.y[v])&(after.argmax(1)==s.y[v])).sum(),hurt=((base.argmax(1)==s.y[v])&(after.argmax(1)!=s.y[v])).sum()))
        put('specialists',cum)
        put('GLMcontrol',rerank(base,groups(s.labels)['GLM'],np.ones(len(v),bool),B[:,5][:,groups(s.labels)['GLM']],.5))
        stats.append(dict(seed=seed,fold=k,cal=cal.tolist(),calD=both.tolist(),seconds=float(u['duration'])))
        print(seed,k,stats[-1])
    np.savez_compressed(path/'pred.npz',**allp,fold=outer,ids=s.data.id.to_numpy(str),labels=s.labels.astype(str),true=s.y,prompt=s.groups.astype(str))
    (O/f'cal{seed}.json').write_text(json.dumps(stats,indent=1))
    pd.DataFrame(measure).to_csv(O/f'experts{seed}.csv',index=False)
    scores=[]
    for key,p in allp.items():
        v=score(s.y,p)
        scores.append(dict(name=key,BA=v,**{f'f{i}':score(s.y[ix],p[ix]) for i,(_,ix) in enumerate(cuts)}))
    print(pd.DataFrame(scores)[['name','BA']])
    pd.DataFrame(scores).to_csv(O/f'folds{seed}.csv',index=False)
    if not seed:
        for i,key in [(3,'D'),(5,'GLM')]:
            np.savez(P/(key+'full.npz'),**fit(X[i],s.y,.05),labels=s.labels.astype(str),columns=cols if i==5 else [])
if __name__=='__main__':
 s.setup()
 for seed in (0,11231,48901):train(seed)
