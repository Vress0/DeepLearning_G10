"""Learn topic affinity from same/different prompt pairs without test labels. Avoid one-author quotas."""
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
def affinity_fit(train,topics):
    views=[]
    for analyzer,ngram in [('word',(1,2)),('char_wb',(3,5))]:
        vec=HashingVectorizer(analyzer=analyzer,n_features=2**19,ngram_range=ngram,stop_words='english' if analyzer=='word' else None,norm=None,alternate_sign=False,dtype=np.float32)
        tf=TfidfTransformer(sublinear_tf=True).fit(vec.transform(train))
        views.append((vec,tf))
    def raw(texts):
        mats=[]
        for vec,tf in views:
            m=tf.transform(vec.transform(texts));mats.append(m)
        return mats
    def features(mats):
        return np.dstack([(x@x.T).toarray() for x in mats])
    sims=features(raw(train));r,c=np.triu_indices(len(train),1)
    y=np.asarray(topics)[r]==np.asarray(topics)[c]
    hard=(sims[r,c,0]>.01)|(sims[r,c,1]>.14)
    take=hard|y
    rows=sims[r[take],c[take]]
    head=LogisticRegression(C=3,max_iter=200).fit(10*rows,y[take])
    def compute(texts):
        return raw(texts)
    return head,compute
def affinity_test(h,matrices,texts):
    n=len(texts)
    if n<2:return np.full(n,-1,int)
    _,inv,count=np.unique(texts,return_inverse=True,return_counts=True)
    keep=np.where(count[inv]==1)[0];ret=np.full(n,-1,int)
    if len(keep)<2 or n>5500:return ret
    score=np.zeros((len(keep),len(keep)),np.float32)
    for coef,x in zip(h.coef_[0],matrices):
        y=x[keep]
        for i in range(0,len(y.indptr)-1,256):score[i:i+256]+=10*coef*(y[i:i+256]@y.T).toarray()
    score+=h.intercept_[0]
    similarity=1/(1+np.exp(-np.clip(score,-30,30)))
    # Average link allows an otherwise good cluster to survive one weak pair.
    tree=linkage(squareform(1-similarity,checks=False),method='average')
    members=fcluster(tree,.30,criterion='distance');size=np.bincount(members)[members]
    valid=(size>=2)&(size<=18);ret[keep[valid]]=members[valid]
    return ret
