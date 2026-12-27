from common13 import *
import diagnosis as ds, fusion,time
from sampling import MODES
import metrics as rescore
from scipy.special import softmax
def replay(name,apply,names,uses_group=False):
 dest=P/name;dest.mkdir(exist_ok=True);pairs=[]
 for tag in ['calD','e11']:
    for key in names:
        for pre in ['','_pre']:pairs.append((tag+pre,tag+'_'+key+pre))
    if 'joint' in names and 'wide' in names:pairs.append((tag+'_wide',tag+'_joint'))
 for mode in MODES:
    for i in range(30):
        f=dest/f'{mode}{i}.npz'
        if f.exists():continue
        t=np.load(D/'kpanels'/f.name);ix=t['ix'];g=t['group'];tick=time.time();out={}
        for tag in ['calD','e11']:
            b=ds.pb(tag,ix);z=ds.z[ix];base=ds.kapply(b,ds.l,z)
            raw={tag:base};raw.update({tag+'_'+key:p for key,p in (apply(tag,ix,b,z,base,g) if uses_group else apply(tag,ix,b,z,base)).items()})
            for key,p in raw.items():
                assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
                out[key+'_pre']=p.argmax(1);out[key]=fusion.blend_batch(p,g).argmax(1)
            assert np.array_equal(out[tag],t['pred'][:,list(t['names']).index(tag+'K')])
        tmp=f.with_suffix('.tmp.npz')
        np.savez(tmp,ix=ix,pred=np.stack(list(out.values()),1).astype('u1'),group=g,accepted=g>=0,times=[time.time()-tick],seed=t['seed'],retry=t['retry'],names=list(out))
        tmp.replace(f)
    print(mode)
 rescore.P=P;rescore.O=O;rescore.compare(name,name+'_',contrasts=pairs)
def kimi(tag,ix,b,z,base):
 return {key:ds.kapply(b,ds.l,z,w,a) for key,w,a in [('wide',1,0),('adopt',0,1),('joint',1,1)]}
if __name__=='__main__':
 ds.init();replay('k13',kimi,['wide','adopt','joint'])
