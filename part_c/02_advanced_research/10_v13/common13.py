from inventory12 import *
import numpy as np
import subsets12
W=Path('../09_v12')
D=W/'private'
subsets12.P=D
metrics=subsets12.metrics
def old(f):
 return np.load(D/(f+'.npz'))
def external():
 a,d,y,parts=subsets12.rows();k=old('k-scale-v1/kcheck')
 orig=pd.read_csv(next(OLD.glob('data/*13k*/train_competition_format.csv')),dtype=str,keep_default_na=False).sample(4000,random_state=6709)
 assert np.array_equal(d.index,orig.id) and np.array_equal(d.text,orig.text) and np.array_equal(d.model,orig.model)
 assert np.array_equal(a['ids'],np.random.default_rng(8443).permutation([f'unlabeled-{i:04d}' for i in range(4000)]))
 for col in ('ids','labels','clusters'):assert np.array_equal(a[col],k[col])
 assert (a['after'].argmax(1)==k['before'].argmax(1)).all()
 return a,k,d,y,parts
def save(name,l,fields=None):
 x=pd.DataFrame(l,columns=fields.split() if fields else None)
 x.to_csv(O/(name+'.csv'),index=False);return x
met='n topics classes base ba delta_pp lo hi draws fixed hurt'
def log(p):return np.log(np.clip(p,1e-14,1))
import fusion;from scipy.special import softmax
def restore(a,g):
   # Undo only the known soft grouping step on our own external validation probabilities.
   z=a.copy()
   for i in range(300):
       pred=fusion.blend_batch(z,g)
       if np.max(abs(pred-a))<1e-10:break
       z=softmax(log(z)+.45*(log(a)-log(pred)),1)
   assert np.max(abs(fusion.blend_batch(z,g)-a))<1e-7
   return z
