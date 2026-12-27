import numpy as np
from scipy.special import softmax
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
def glm_cols(labels):
    return [list(labels).index(x) for x in ('glm-5.3','glm-5.3-flash','claude-fable-5')]
def queue(p,labels,mass=.20):
    sub=p[:,glm_cols(labels)]
    active=(sub.sum(1)>=mass)&(p.max(1)<.94)&(np.sort(sub,axis=1)[:,-2]>.015)
    # Choose rows for likelihood evaluation using only existing probability estimates.
    priority=sub.sum(1)-sub.max(1)+np.min(sub,1)*.5
    return np.argsort(-priority,kind='stable')[active[np.argsort(-priority,kind='stable')]]
def specialist(p,labels,ix,z,weight=.75):
    updated=p.copy();c=glm_cols(labels)
    idx=np.ix_(ix,c)
    base=p[idx];raw=z[:,c]
    updated[idx]=softmax(np.log(np.clip(base,1e-30,1))+weight*raw,1)*base.sum(1,keepdims=True)
    return updated
def encoder(train_text):
    h=HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,analyzer='word',stop_words='english')
    transform=TfidfTransformer(sublinear_tf=True).fit(h.transform(train_text))
    return lambda texts:transform.transform(h.transform(texts))
def confidence(X,groups):
    groups=np.asarray(groups,dtype=str)
    sim=(X@X.T).toarray()
    vals=sim[np.triu(groups[:,None]!=groups,1)]
    return float(np.clip(np.quantile(vals,.99990),.12,.26))
def predict_clusters(x,texts,minimum):
    # Only complete-link clusters with direct support for every pair. Duplicates abstain.
    n=len(texts);r=np.full(n,-1,int)
    if n<2 or n>7000:return r
    a,counts=np.unique(np.asarray(texts),return_counts=True)
    unique=np.flatnonzero(~np.isin(texts,a[counts>1]))
    if len(unique)<2:return r
    sim=(x[unique]@x[unique].T).toarray()
    ag=fcluster(linkage(squareform(1-np.clip(sim,0,1),checks=False),method='complete'),t=1-minimum,criterion='distance')
    ok=(np.bincount(ag)[ag]>=2)&(np.bincount(ag)[ag]<=18)
    r[unique[ok]]=ag[ok]
    return r
def blend_batch(p,g,exempt=.15):
    # Independent slack for each row. Neither hard assignments nor a required group size.
    sel=np.flatnonzero(g>=0)
    if len(sel)<2:return p.copy()
    sel=sel[np.argsort(g[sel])]
    bounds=np.r_[0,np.flatnonzero(np.diff(g[sel]))+1]
    lookup=np.searchsorted(bounds,np.arange(len(sel)),side='right')-1
    w=p[sel]*(1-exempt);availability=np.ones_like(w)
    for _ in range(20):
        alloc=w*availability
        demand=w/(exempt+np.maximum(0,alloc.sum(1,keepdims=True)-alloc))
        comp=np.add.reduceat(demand,bounds,axis=0)[lookup]-demand
        availability=.5*availability+.5/(1+np.maximum(0,comp))
    post=p[sel]*(exempt+(1-exempt)*availability)
    q=p.copy();q[sel]=post/post.sum(1,keepdims=True)
    return q
