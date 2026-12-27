"""Deployable 115-feature hybrid. No filenames, labels or identities of examples are decision features."""
import numpy as np
from scipy.special import softmax,log_softmax
def pbhead(x,y,test):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from lightgbm import LGBMClassifier
    # Match the contiguous row slices used by all five folds, including at full fit.
    x=np.ascontiguousarray(x,dtype=np.float64)
    test=np.ascontiguousarray(test,dtype=np.float64)
    sc=StandardScaler().fit(x)
    xt=sc.transform(x);v=sc.transform(test)
    lr=LogisticRegression(C=.025,max_iter=1000).fit(xt,y)
    votes=[]
    for seed in (42,1042,2042):
        model=LGBMClassifier(objective='multiclass',num_class=18,n_estimators=220,learning_rate=.03,num_leaves=15,min_child_samples=25,subsample=.8,colsample_bytree=.7,reg_alpha=1.,reg_lambda=5.,random_state=seed,verbose=-1,n_jobs=4)
        votes.append(model.fit(xt,y).predict_proba(v))
    return np.log(np.maximum(.55*lr.predict_proba(v)+.45*np.mean(votes,axis=0),1e-8))
def invtemp(p,target):
    z=np.log(np.clip(p,1e-30,1))
    lo,hi=.05,15.
    for _ in range(26):
        mid=np.sqrt(lo*hi);lp=log_softmax(z*mid,axis=1)
        if -(np.exp(lp)*lp).sum(1).mean()>target:lo=mid
        else:hi=mid
    return np.clip(np.sqrt(lo*hi),.6,2.4)
def hybrid(p,labels,ids,ll,alpha=.55,marg=1.2,scale=1.,power=None):
    if len(ids)==0:return p.copy()
    glm=[list(labels).index(c) for c in ['glm-5.3','glm-5.3-flash']]
    pri=p[:,glm].sum(1)
    rank=np.argsort(np.argsort(-pri,kind='stable'),kind='stable')
    ramp=np.clip((rank[ids]/len(p)-.3)/.1,0,1)
    w=alpha+.1*ramp[:,None]
    other=np.exp(ll[:,[i for i in range(18) if i not in glm]]).sum(1,keepdims=True)
    diff=np.zeros_like(ll);diff[:,glm]=ll[:,glm]-np.log(other.clip(1e-8)/16)
    if power is None and len(p)<32:power=(1.,1.)
    t1,t2=power if power is not None else (invtemp(p,.5692304418233374),invtemp(p,.9))
    boost=(1-w)*1.5/t1*ll+w*marg/t2*diff
    q=p.copy();q[ids]=softmax(np.log(p[ids].clip(1e-30))+scale*boost,axis=1)
    return q
