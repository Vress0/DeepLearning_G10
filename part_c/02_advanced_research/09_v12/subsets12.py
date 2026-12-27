"""Transparent partial-label sensitivities. Never impute scores for unrepresented classes."""
from inventory12 import *
import numpy as np
def rows():
 t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 a=np.load(P/'scale-check-v1/baseline.npz')
 frame=t.loc[np.load(P/'stress_extra.npz')['ids']]
 dev=t.loc[np.load(P/'external11.npz')['ids']]
 y=frame.model.map(list(a['labels']).index).values
 fresh=~(frame.ancestry_group_id.isin(dev.ancestry_group_id)|frame.prompt_id.isin(dev.prompt_id)|frame.text.isin(dev.text))
 clean=~frame.evidence_tier.isin(['unverified_gateway','dated_qwen'])
 return a,frame,y,dict(all=np.ones(len(y),bool),unseen=fresh.values,traceable=clean.values,unseen_traceable=(fresh&clean).values,development=frame.index.isin(dev.index))
def metrics(before,after,y,g):
    idx,truth=np.unique(y,return_inverse=True)
    ngrp,grp=np.unique(g,return_inverse=True)
    n=len(ngrp);w=np.random.default_rng(11).multinomial(n,[1/n]*n,3000).astype(float)
    cnt=np.zeros((n,len(idx)));old=np.zeros_like(cnt);new=np.zeros_like(cnt)
    ob=before.argmax(1)==y;oa=after.argmax(1)==y
    np.add.at(cnt,(grp,truth),1);np.add.at(old,(grp,truth),ob);np.add.at(new,(grp,truth),oa)
    den=w@cnt;valid=(den.min(1)>0)
    ci=np.percentile((w[valid]@(new-old)/den[valid]).mean(1)*100,[2.5,97.5])
    p,q=[(m.sum(0)/cnt.sum(0)).mean() for m in (old,new)]
    return [len(y),n,len(idx),p,q,(q-p)*100,*ci,valid.sum(),(~ob&oa).sum(),(ob&~oa).sum()]
def audit():
 a,frame,y,groups=rows()
 out=[];rec=[]
 for name,mask in groups.items():
    out.append([name,*metrics(a['before'][mask],a['after'][mask],y[mask],frame.ancestry_group_id[mask])])
    for i,cl in enumerate(a['labels']):
        use=(y==i)&mask
        old=a['before'][use].argmax(1)==i;new=a['after'][use].argmax(1)==i
        rec.append([name,cl,use.sum(),old.sum(),new.sum(),(new&~old).sum(),(old&~new).sum(),(new.sum()-old.sum())/use.sum() if use.sum() else None])
 f=pd.DataFrame(out,columns='group n prompts classes base BA delta lo hi valid_draws fixed hurt'.split())
 f.to_csv(O/'subsets.csv',index=False)
 pd.DataFrame(rec,columns='group label n old new fixed hurt delta_recall'.split()).to_csv(O/'subsets-recall.csv',index=False)
 print(f.to_string(index=False))
if __name__=='__main__':audit()
