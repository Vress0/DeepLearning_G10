"""Group-disjoint local trials; no labels or prompt IDs needed for deployment."""
from pathlib import Path
import hashlib,json,time,resource,re,zlib,unicodedata,sys,os
import numpy as np
import pandas as pd
from scipy.special import softmax,log_softmax
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score as BA, f1_score,confusion_matrix
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from inputs import inputs, validate_split, PRIV,LAB,require
from evaluate import paired
from lora_v9 import read_original
from matching import match_probabilities
from v9 import fit_v9_views,transform_v9,v9_evidence
ROOT=Path(__file__).resolve().parent
P=ROOT/'private';A=P/'assets';OUT=ROOT/'results'
O=P/'oof';O.mkdir(exist_ok=True)
sys.path.insert(0,str(LAB.parents[1]/'output/PartCD'))
from compare_oof import load_d_frozen
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(z,key):
 with np.load(PRIV/(z+'.npz'),allow_pickle=False) as x:
  require(np.array_equal(x['ids'],data.id) and np.array_equal(x['labels'],labels),'cache order')
  return x[key].astype(float)
def setup():
 global ds,data,labels,y,fold,groups,txt,idx,split,baseline,fingerprint
 ds=inputs();data=ds.d;labels=ds.labels.astype(str);y=ds.y;groups=ds.groups;txt=ds.text
 fold=data.fold.to_numpy();idx=np.arange(len(data));split=[(idx[fold!=i],idx[fold==i]) for i in range(5)]
 for t,v in split: validate_split(ds,t,v)
 assert sorted(np.concatenate([v for t,v in split]))==list(idx)
 word=read('v9_oof','Word')
 q=np.zeros_like(word)
 for k,(_,v) in enumerate(split): q[v]=read_original(LAB/f'local/g10_v6_fold{k}.zip',k,data,labels)
 baseline=.8*word+.2*q
 assert abs(BA(y,baseline.argmax(1))-.6375391499)<1e-8
 fingerprint=hashlib.sha256((sha(__file__)+sha(PRIV/'v9_oof.npz')+sha(ds.files[0])+sha(ds.files[1])).encode()).hexdigest()
 return word,q
def prob(x):
 require(x.shape==(len(data),18) and np.isfinite(x).all() and x.min()>=0 and np.allclose(x.sum(1),1,atol=2e-5),'invalid predictions')
 return x
def log(p):return np.log(p.clip(1e-14))
def boot(p,r):
 pred=pd.DataFrame({'a':labels[p.argmax(1)],'b':labels[r.argmax(1)]})
 row=paired(data,pred,[('a','b')]).iloc[0]
 return [100*row[k] for k in ['oof_delta','lower','upper']]
def record(id,name,fn,ref='C00',scope='grouped',params='',priority='A',cost=0):
 dest=O/(id+'.npz')
 if dest.exists():
  with np.load(dest) as a:
   if str(a['fingerprint'])==fingerprint and str(a['name'])==name:
    return prob(a['p'])
 start=time.monotonic();p=prob(fn());pred=p.argmax(1)
 sec=time.monotonic()-start+cost
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576
 base=baseline if ref=='C00' else np.load(O/(ref+'.npz'))['p']
 f=[BA(y[v],pred[v]) for t,v in split]
 delta,lo,hi=boot(base,p); cm=confusion_matrix(y,pred,labels=range(18))
 info=dict(id=id,name=name,control=ref,scope=scope,params=params,priority=priority,seed=42,BA=BA(y,pred),Macro_F1=f1_score(y,pred,average='macro'),mean=np.mean(f),sd=np.std(f,ddof=1),**{f'fold{i}':a for i,a in enumerate(f)},delta_pp=delta,lo95_pp=lo,hi95_pp=hi,seconds=sec,peak_process_mib=rss,artifact='private/oof/'+id+'.npz')
 temp=dest.with_suffix('.tmp')
 with temp.open('wb') as fh: np.savez_compressed(fh,fingerprint=fingerprint,name=name,ids=data.id.to_numpy(str),labels=labels,fold=fold,true=y,pred=pred,p=p,cm=cm,recall=cm.diagonal()/cm.sum(1),meta=json.dumps(info,ensure_ascii=False))
 temp.replace(dest);print(id,name,'%.4f %.4f Δ%+.2f [%+.2f,%+.2f] %.1fs'%(info['BA'],info['Macro_F1'],delta,lo,hi,sec),flush=True)
 return p
def dense(X,cv=None,yy=None,reg=.05,project=False):
 out=np.zeros((len(y),18));target=y if yy is None else yy
 for t,v in (cv or split):
  stages=[StandardScaler()]
  if project: stages+=[PCA(n_components=96,svd_solver='randomized',random_state=42)]
  m=make_pipeline(*stages,LogisticRegression(C=reg,max_iter=500,random_state=42))
  out[v]=m.fit(X[t],target[t]).predict_proba(X[v])
 return out
def ngram(text,kind,span,seed=42,gram=False):
 out=np.zeros_like(baseline)
 for t,v in split:
  vec=TfidfVectorizer(analyzer=kind,ngram_range=span,min_df=3,max_features=48000,dtype=np.float32,sublinear_tf=True,lowercase=False,token_pattern=r'(?u)\b\w+\b' if kind=='word' else None)
  a=vec.fit_transform(text[t]);b=vec.transform(text[v])
  if gram:
   h=StandardScaler().fit(ds.blocks['122'][t])
   from scipy.sparse import hstack
   def cat(x,i):return hstack((x,.075*h.transform(ds.blocks['122'][i]))).tocsr()
   a,b=cat(a,t),cat(b,v)
  m=SGDClassifier(loss='log_loss',alpha=.00008,average=True,max_iter=28,tol=None,random_state=seed,n_jobs=2).fit(a,y[t])
  out[v]=softmax(m.decision_function(b),axis=1)
 return out
def mask(text):
 return ' '.join(t if t.lower() in ENGLISH_STOP_WORDS or not t.isalpha() else '*' for t in re.findall(r'\w+|[^\w\s]',text))
def typography(s):
 b=s.encode();tt=s.split()
 return [len(s),len(b),len(tt),len(zlib.compress(b))/max(1,len(b)),len(set(tt))/max(len(tt),1)]+[len(re.findall(k,s)) for k in ['—',' — ','–','“','”','’',"'","-",r'\s{2,}',r'\n','[A-Z]','[^\\x00-\\x7f]',r'\*\*',r'\d+',r'\b\w+ly\b',r'\b\w+ing\b',r'\b\w+ed\b']]
def table(path):
 a=pd.read_csv(path,dtype={'id':str});assert a.id.is_unique and set(a.id)==set(data.id)
 return a.set_index('id').loc[data.id]
def sets(z,mode,truth=False):
 out=np.zeros_like(z)
 for t,v in split:
  if truth: g=pd.factorize(groups[v])[0]
  else:
   views=fit_v9_views(txt[t],groups[t],False)
   w,_=transform_v9(views,txt[v]);first,inv,_,keep=v9_evidence(txt[v],w,None,None,18)
   g=keep[inv]
  out[v]=adjust(z[v],g,mode)
 return out
def adjust(z,g,mode):
 p=softmax(z,axis=1)
 if mode=='soft':return match_probabilities(z/2.5,g,exempt=.15)
 if mode=='strict':return match_probabilities(z/2.5,g,exempt=.01)
 for j in np.unique(g[g>=0]):
  v=np.flatnonzero(g==j)
  if not 2<=len(v)<=18:continue
  if mode=='reject':
   cost=np.column_stack((-log(p[v]),np.full((len(v),len(v)),-np.log(.15))))
   i,c=linear_sum_assignment(cost);ok=c<18
   p[v[i[ok]]]=.45*p[v[i[ok]]]+.55*np.eye(18)[c[ok]]
  elif mode=='sink':
   m=p[v].copy()
   for _ in range(14):
    m=m/np.maximum(1,m.sum(0))**.7
    m/=m.sum(1,keepdims=True)
   p[v]=.8*m+.2*p[v]
  elif mode=='center':
   p[v]=softmax(z[v]-.5*z[v].mean(0),axis=1)
 return p
def round1():
 word,q=setup()
 record('C00','V9 Word + LoRA',lambda:baseline,scope='G10 replay',params='0.8/0.2',priority='S')
 record('C01','V9 Word',lambda:word,scope='G10 replay')
 record('C02','Qwen2.5-7B LoRA',lambda:q,scope='G10 replay')
 row=record('C03','Row + LoRA',lambda:.8*read('v9_oof','Row')+.2*q,scope='G10 replay')
 record('C04','S3',lambda:ds.p3,scope='G10 replay')
 record('C05','D Frozen DeBERTa',lambda:load_d_frozen(data,labels),'C04','D Phase3 replay')
 for k in ('soft','strict','reject','sink','center'):
  record('M0'+str(['soft','strict','reject','sink','center'].index(k)+1),k,lambda:sets(log(row),k),'C03',params='estimated groups')
 record('M06','Oracle grouping',lambda:sets(log(row),'strict',True),'M02','oracle only',priority='D')
 for j,(m,name) in enumerate([('E02','94'),('E03','122'),('E05','RoBERTa'),('E06','RoBERTa+122'),('E07','Qwen 1.5B'),('E09','1.5B+7B')]):
  record('H%02d'%j,name,lambda:read('oof',m),'H00' if j==1 else 'C04','G10 replay',m)
 g=table(next(A.glob('glm53*/features_384.csv')));k=table(next(A.glob('ntl-reference*/q3_4b_features.csv')))
 rr=table(next(A.glob('ntl-reference*/q3_8b_features.csv')))
 sub=lambda cols:g[[c for c in g if c.split(':')[-1] in cols]].to_numpy()
 z=np.column_stack([g,k,rr]); assert np.isfinite(z).all()
 for j,(n,x) in enumerate([('GLM mean',sub(['lp_mean'])),('GLM nll ranks',sub(['lp_mean','lp_std','logrank_mean','top1','top5','top20','rank_ge100'])),('GLM split',sub(['lp_mean','lp_mean_first','lp_mean_second'])),('GLM all',g),('GLM + Q4',np.column_stack([g,k])),('GLM + Q4 + Q8',z),('GLM vs Q8',np.column_stack([g.to_numpy()[:,:len(rr.columns)]-rr.to_numpy(),g.to_numpy()[:,len(rr.columns):]-rr.to_numpy()])),('GLM + Q4 + Q8 + style',np.column_stack([z,ds.blocks['122']])),('GLM + Q4 + Q8 + frozen',np.column_stack([z,ds.blocks['R']])),('Typography',np.array([typography(s) for s in txt]))]):
  record('L%02d'%j,n,lambda:dense(np.asarray(x)),'L00' if j else 'C04',params='LR .05')
 for j,(n,text,kind,span) in enumerate([('word',txt,'word',(1,2)),('raw char',txt,'char',(3,5)),('NFKC',np.array([unicodedata.normalize('NFKC',s) for s in txt]),'char',(3,5)),('trim whitespace',np.array([' '.join(s.split()) for s in txt]),'char',(3,5)),('mask',np.array(list(map(mask,txt))),'char',(3,5)),('bytes',np.array([s.encode().decode('latin1') for s in txt]),'char',(3,5)),('char wb',txt,'char_wb',(3,5)),('word + style',txt,'word',(1,2))]):
  record('T%02d'%j,n,lambda:ngram(text,kind,span,gram=j==7),'T01' if j>=2 and j!=7 else ('T00' if j==7 else 'C04'),params=str(span))
 record('T08','RoBERTa PCA96',lambda:dense(ds.blocks['R'],project=True),'H02')
 record('T09','Word + char + style',lambda:(np.load(O/'T07.npz')['p']+np.load(O/'T01.npz')['p'])/2,'T07')
if __name__=='__main__':round1()
