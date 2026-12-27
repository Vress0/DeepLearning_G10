"""Training-only length shift and official fine-tuning of public SGD weights."""
import time
from sklearn.linear_model import SGDClassifier
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfTransformer
from pool import vectorizer,clean
import numpy as np,pandas as pd
import study as s
from round2 import cached

def run():
    s.setup()
    if (s.O/'Y04.npz').exists():return
    raw=pd.read_parquet(next(s.A.glob('ntl-130*/ntl_merged_external.parquet')))
    pool,stats=clean(raw,s.data)
    begin=time.monotonic();hasher=vectorizer('word')
    with np.load(s.P/'pool_word_all.npz') as z:
        transform=TfidfTransformer(sublinear_tf=True);transform.idf_=z['idf']
        src=transform.transform(hasher.transform(pool.text),copy=False)
        tgt=transform.transform(hasher.transform(s.txt))
        col=pd.Index(z['labels']).get_indexer(s.labels)
        assert min(col)>=0
        W=z['coef'][col];b=z['bias'][col]
        pred=np.zeros_like(s.baseline);base=np.zeros_like(pred);tuned=pred.copy()
        bins=[50,80,100,120,150,175,200,250,350,500]
        i=np.digitize(pool.text.str.split().str.len(),bins)
        j=np.digitize(s.data.text.str.split().str.len(),bins)
        ys=pd.Index(s.labels).get_indexer(pool.model)
        def hist(ix):
            x=np.bincount(ix,minlength=11)+1
            return x/x.sum()
        def classifier():
            return SGDClassifier(loss='modified_huber',alpha=1e-5,average=True,max_iter=9,tol=None,class_weight='balanced',n_jobs=2,random_state=42)
        for t,v in s.split:
            wt=np.clip(hist(j[t])/hist(i),.2,4)[i].astype('f')
            m=classifier().fit(src,ys,sample_weight=wt)
            pred[v]=softmax(m.decision_function(tgt[v]),1)
            print('domain',s.fold[v[0]],round(time.monotonic()-begin,1),flush=True)
            for warm,out in [(True,tuned),(False,base)]:
                clf=SGDClassifier(loss='log_loss',alpha=1e-5,learning_rate='constant',eta0=.05,average=True,max_iter=6,tol=None,n_jobs=2,random_state=42)
                kwargs=dict(coef_init=W.astype('f').copy(),intercept_init=b.astype('f').copy()) if warm else {}
                clf.fit(tgt[t],s.y[t],**kwargs)
                out[v]=softmax(clf.decision_function(tgt[v]),1)
    sec=time.monotonic()-begin
    for k,name,p,ref in [('Y00','length weighted',pred,'X00'),('Y01','official cold',base,'I01'),('Y02','official warm',tuned,'Y01'),('Y03','warm vs external',tuned,'X00')]:
        if k=='Y03':continue
        s.record(k,name,lambda:p,ref,'G10 transfer',params='word 2^18 length weights [.2,4] shared elapsed',cost=sec)
    s.record('Y04','length + char',lambda:.5*pred+.5*cached('X04'),'X08','G10 transfer')
if __name__=='__main__':run()
