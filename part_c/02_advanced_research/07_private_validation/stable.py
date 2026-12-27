"""Repeat the W16/W21 protocol without changing the recipe. Export fold weights for local replay."""
import hashlib
import time
import numpy as np,pandas as pd
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,balanced_accuracy_score as BA
from round2 import cached,stackfit,features
import study as s
from study import log,record

def representation():
    x=features();aux=[]
    for model in ['gemma12b','llama8b','q35_2b']:
        aux.append(s.table(next(s.A.glob('ntl-reference*/'+model+'_features.csv'))).to_numpy(float))
    with np.load(next(s.P.glob('roberta-base-*.npz'))) as z:
        assert np.array_equal(z['ids'],s.data.id)
        aux.append(z['z'][:,2])
    return [*x,np.load(next(s.P.glob('D_rebuilt/*/matrix.npy'))),np.column_stack(aux)]
def repeat(views,cv,save=False):
    point=np.zeros_like(s.baseline);match=point.copy();minus=point.copy();seen=np.zeros(len(point),int)
    for i,(t,v) in enumerate(cv):
        s.validate_split(s.ds,t,v)
        seen[v]+=1
        inner=np.zeros((len(t),5,18))
        for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
            assert not set(s.groups[t[a]])&set(s.groups[t[b]])
            for j,x in enumerate(views):inner[b,j]=stackfit(x,s.y,t[a],t[b])
        y=s.y[t]
        recall=np.stack([((inner[y==c].argmax(2)==c).sum(0)+4)/((y==c).sum()+8) for c in range(18)],1)
        state={};outer=[];factors=[]
        for j,x in enumerate(views):
            lp=log(inner[:,j])
            factors.append(min([.25,.5,.75,1.,1.5,2.],key=lambda u:log_loss(y,softmax(lp*u,1))))
            sc=StandardScaler().fit(x[t])
            clf=LogisticRegression(C=.05,max_iter=800,random_state=42).fit(sc.transform(x[t]),y)
            assert np.array_equal(clf.classes_,np.arange(18))
            for k,val in [('mean',sc.mean_),('scale',sc.scale_),('coef',clf.coef_),('intercept',clf.intercept_)]:state[f'{k}_{j}']=val
            restore=StandardScaler()
            restore.mean_=state[f'mean_{j}'];restore.scale_=state[f'scale_{j}']
            restore.n_features_in_=x.shape[1];scaled=restore.transform(x[v])
            np.testing.assert_array_equal(scaled,sc.transform(x[v]))
            z=scaled@clf.coef_.T+clf.intercept_
            prob=softmax(z,1)
            np.testing.assert_allclose(prob,clf.predict_proba(sc.transform(x[v])),atol=1e-6)
            outer.append(log(prob))
        z=np.stack(outer,1)*np.array(factors)[None,:,None]
        views9=s.fit_v9_views(s.txt[t],s.groups[t],False)
        w,_=s.transform_v9(views9,s.txt[v]);_,inverse,_,g=s.v9_evidence(s.txt[v],w,None,None,18)
        def infer(keep):return (z[:,keep]*softmax(6*recall[keep],0)).sum(1)
        raw=infer([0,1,2,3,4])
        point[v]=softmax(raw,1)
        match[v]=s.adjust(log(point[v]),g[inverse],'strict')
        minus[v]=s.adjust(log(softmax(infer([0,1,2,4]),1)),g[inverse],'strict')
        if save:
            out=s.P/'W21';out.mkdir(exist_ok=True)
            np.savez_compressed(out/f'fold{i}.npz',**state,recall=recall,factors=factors,labels=s.labels,idf=views9[0].idf_,valid=s.data.id.to_numpy(str)[v],train=s.data.id.to_numpy(str)[t])
    assert (seen==1).all()
    return point,match,minus

def run():
    s.setup();views=representation()
    if not (s.P/'W21/verified.txt').exists():
        for p,id in zip(repeat(views,s.split,True),['W16','W21','W21x']):
            np.testing.assert_allclose(p,cached(id),atol=1e-6)
    (s.P/'W21/verified.txt').write_text('OOF parity within 1e-6')
    rows=[]
    for j,seed in enumerate([13,42,83]):
        cv=list(GroupKFold(5,shuffle=True,random_state=seed).split(s.y,groups=s.groups))
        if (s.O/f'F{j+1}2.npz').exists():
            pred=[cached(f'F{j+1}{n}') for n in range(3)]
        else:
            start=time.monotonic()
            pred=repeat(views,cv)
            for n,name in enumerate(['pointwise','matched','noD matched']):
                record(f'F{j+1}{n}','W repeat '+name+' '+str(seed),lambda:pred[n],['W16','W21','W21x'][n],'other split',params=str(seed),cost=time.monotonic()-start)
        rows.append([seed,*[BA(s.y,p.argmax(1)) for p in pred],*s.boot(pred[2],pred[1])])
        print(rows[-1],flush=True)
    pd.DataFrame(rows,columns=['seed','W16','W21','W21_noD','D_pp','lo95','hi95']).to_csv(s.OUT/'repeated.csv',index=False)
if __name__=='__main__':run()
