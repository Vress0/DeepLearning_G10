"""Versioned word and character transfer, no competition labels used to train the source model."""
import re, json, time, resource, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score as ba
from scipy.sparse import vstack

ROOT=Path(__file__).resolve().parent
P=ROOT/'private'
def key(s):return re.sub(r'\W+','',s.casefold())
def clean(raw,train):
 norm=raw.text.map(key)
 banned=set(train.text.map(key))
 hit=norm.isin(banned)|norm.str[:150].isin({s[:150] for s in banned})
 group=raw.prompt_group.fillna(raw.id)
 ok=~group.isin(group[hit]) & ~raw.neardup_drop & ~raw.label_conflict & raw.style_ok & (raw.served_status!='variant_or_mismatch') & ~norm.duplicated() & raw.model.isin(train.model)
 a=raw[ok].reset_index(drop=True)
 assert not set(a.text.map(key))&banned
 return a,dict(raw=len(raw),exact=int(norm.isin(banned).sum()),prefix_or_exact=int(hit.sum()),kept=len(a),sources=int(a.source.nunique()))
def vectorizer(view):
 return HashingVectorizer(n_features=2**18,ngram_range=(1,2) if view=='word' else (3,5),analyzer=view,alternate_sign=False,norm=None,token_pattern=r'(?u)\w+|[^\s\w]' if view=='word' else None,dtype=np.float32)
def transform(texts,view,idf):
 f=TfidfTransformer(sublinear_tf=True);f.idf_=idf
 return f.transform(vectorizer(view).transform(texts))
def run():
 t=time.monotonic()
 src=next((P/'assets').glob('ntl-130*/ntl_merged_external.parquet'))
 train=pd.read_csv(ROOT.parents[1]/'name-that-llm/train.csv',dtype=str)
 data,stats=clean(pd.read_parquet(src),train)
 stats['sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
 (ROOT/'results/pool.json').write_text(json.dumps(stats,indent=2))
 pd.crosstab(data.source,data.model).to_csv(ROOT/'results/pool_sources.csv')
 print(stats,flush=True)
 for view in ['word','char']:
  t=time.monotonic(); vv=vectorizer(view)
  X=vv.transform(data.text);Y=vv.transform(train.text)
  print(view,X.shape,X.nnz,time.monotonic()-t,flush=True)
  tf=TfidfTransformer(sublinear_tf=True)
  X=tf.fit_transform(X) if view=='word' else tf.fit(X).transform(X,copy=False)
  Y=tf.transform(Y)
  for tag,mask in [('all',np.ones(len(data),bool)),('verified',data.served_status.eq('verified').to_numpy()),('no_top',data.source.ne(data.source.value_counts().index[0]).to_numpy()),('tier1',data.tier.eq(1).to_numpy())]:
   f=P/f'pool_{view}_{tag}.npz'
   if f.exists(): continue
   start=time.monotonic()
   y=data.model.to_numpy()[mask]
   if len(set(y))<18:print('missing',tag,set(train.model)-set(y));continue
   clf=SGDClassifier(loss='modified_huber',alpha=1e-5,average=True,max_iter=9,tol=None,class_weight='balanced',n_jobs=2,random_state=42)
   clf.fit(X if mask.all() else X[mask],y)
   raw=clf.decision_function(Y);sec=time.monotonic()-start
   np.savez_compressed(f,labels=clf.classes_.astype(str),scores=raw,ids=train.id.to_numpy(dtype=str),idf=tf.idf_,coef=clf.coef_,bias=clf.intercept_,seconds=sec,total_s=time.monotonic()-t,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
   print(view,tag,len(y),ba(train.model,clf.classes_[raw.argmax(1)]),sec,flush=True)
  del X,Y
if __name__=='__main__':run()
