"""Additional diagnostic from the real 4k batch; no hidden competition test labels."""
from topics12 import *
def data():
   out=np.load(P/'scale-check-v1/baseline.npz');a=out['after'];g=out['clusters']
   raw=pd.read_csv(next(OLD.glob('data/*13k*/train_competition_format.csv')),dtype=str,keep_default_na=False).sample(4000,random_state=6709)
   df=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[raw.id]
   assert np.array_equal(df.text,raw.text)
   return a,g,df,list(out['labels']),out
def restore(a,g):
   # Undo only the known soft grouping step on our own external validation probabilities.
   z=a.copy()
   for i in range(300):
       pred=fusion.blend_batch(z,g)
       if np.max(abs(pred-a))<1e-10:break
       z=softmax(log(z)+.45*(log(a)-log(pred)),1)
   assert np.max(abs(fusion.blend_batch(z,g)-a))<1e-7
   return z
def evaluate():
   a,g,df,labels,out=data();y=df.model.map(labels.index).values;groups=df.ancestry_group_id.values
   idx=np.flatnonzero(~df.index.isin(np.load(P/'external11.npz')['ids']));s.setup()
   t=time.time();head,vec=affinity_fit(s.txt,s.groups)
   ng=affinity_test(head,vec(df.text),df.text)
   elapsed=time.time()-t
   z=restore(a,g)
   b=fusion.blend_batch(z,ng)
   rows=[]
   for k,r in [('word',a),('affinity',b),('average',.5*(a+b))]:
      for tag,i in [('all',np.arange(len(g))),('fresh',idx)]:
          rows.append([k,tag,elapsed if k!='word' else 0,*measure(a[i],r[i],y[i],groups[i])])
   pd.DataFrame(rows,columns='method sample seconds baseline BA pp lo hi fixed hurt'.split()).to_csv(O/'stress_extra.csv',index=False)
   np.savez(P/'stress_extra.npz',new=ng,orig=g,pre=z,after=b,ids=df.index.to_numpy(str))
   for key,grp in [('existing',g),('new',ng)]:
      chosen=np.triu((grp[:,None]==grp[None,:])&(grp[:,None]>=0),1);i,j=np.where(chosen)
      eq=groups[i]==groups[j];print(key,len(i),eq.mean(),(y[i]==y[j]).mean())
if __name__=='__main__':evaluate()
