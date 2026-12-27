"""Export per-token likelihood on a public, fixed reference subset, no competition test input."""
import numpy as np,ast
from inventory12 import *
def select(p,labels,cut=.06):
 i=list(labels).index('kimi-k3')
 return (np.argsort(-p)[:,:3]==i).any(1)&(p[:,i]>cut)&(p.max(1)<.98)
def selection():
 s=np.load(P/'scale-check-v1/baseline.npz');raw=np.load(P/'stress_extra.npz')
 e=np.load(P/'external11.npz');f=np.load(P/'hybrids.npz')
 names=list(s['labels']);assert names==list(e['labels'])
 ids=list(raw['ids'][select(raw['pre'],names,.015)])+list(e['ids'][select(f['externalA'],names,.015)])
 ids=list(dict.fromkeys(ids))
 tr=pd.read_csv(P/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False)
 anchors=tr.groupby('model').sample(10,random_state=1912).id.to_list()
 assert not set(ids)&set(anchors)
 return anchors,list(map(str,ids)),list(map(str,names))
def build():
 train,ext,names=selection()
 old=V/'package-kimi-trial'
 meta=json.load(open(old/'kernel-metadata.json'));meta.update(id='shenryan/g10-v12-audit-kimi',title='G10 V12 Audit Kimi',code_file='v12.ipynb',kernel_sources=[])
 meta['dataset_sources']=meta['dataset_sources'][1:]
 src=cells(old/'v11.ipynb')[1]
 worker=ast.literal_eval(src.splitlines()[0].split('=',1)[1])
 hashes=ast.literal_eval(next(l for l in worker.splitlines() if 'z,idx,raw=kimi(' in l).split("job['limit'],")[1][:-1])
 lib=(V/'kimi.py').read_text().replace('[:512]','[:192]').replace('ll=np.empty((len(idx),2))','ll=np.zeros((len(idx),192,4),dtype="f")').replace('ll[i]=[lp.mean(),lp[16:].mean() if len(lp)>16 else lp.mean()]','ll[i,:len(lp)]=np.column_stack([out[k][j] for k in ("logp","ent","m2","top1")])')
 body='import pandas as pd\nanchors,external,names,hashes='+repr((train,ext,names,hashes))+'''
root=Path('/kaggle/input')
tr=next(p for p in root.rglob('train.csv') if p.parent.name=='name-that-llm')
ex=next(root.rglob('train_competition_format.csv'))
def txt(f,ids):return pd.read_csv(f,dtype=str,keep_default_na=False,usecols=['id','text']).set_index('id').loc[ids].text.tolist()
texts=txt(ex,external)+txt(tr,anchors)
z,idx,t=kimi(root,texts,names,90000,hashes)
assert t.ndim==3 and np.isfinite(t).all()
np.savez_compressed('signals.npz',ids=np.array(external+anchors)[idx],token=t,probe=z)
print('signal export',len(t))
'''
 nb=json.load(open('package-paired-hybrid/v12.ipynb'))
 nb['cells']=[]
 for c in [lib,body]:
    compile(c,'int3','exec')
    nb['cells'].append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=c.splitlines(True),id=h(c)[:9]))
 dest=P/'package-audit-kimi';dest.mkdir(exist_ok=True)
 for f,item in [('kernel-metadata.json',meta),('v12.ipynb',nb)]:
    path=dest/f;body=json.dumps(item,ensure_ascii=False,indent=1)
    if (P/'audit-kimi-v1/push.json').exists():assert path.read_text()==body
    else:path.write_text(body)
 print(len(train),len(ext),names[16],hashes)
if __name__=='__main__':build()
