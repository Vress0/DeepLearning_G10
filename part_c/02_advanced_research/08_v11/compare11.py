from learning import *
import fusion
from inference import LABELS
from sklearn.metrics import log_loss
def load():
 d=np.load(P/'external.npz')
 def aligned(name):
    a=np.load(P/('specialist-trial-v1/'+name+'.npz'))
    assert np.array_equal(d['ids'],a['ids'])
    return a['z']
 m={'native':d['native'].mean(0),'q8v5':d['q8v5'].mean(0),'q14v5':d['q14v5'].mean(0),'Q':aligned('Q'),'D':aligned('D')}
 a=np.load(P/'open23-external.npz');ix=pd.Index(a['ids']).get_indexer(d['ids']);assert min(ix)>=0
 m['N']=a['z'][ix][:,[list(a['labels']).index(s) for s in LABELS]]
 return d,m
def compare():
 d,m=load();targets=d['y'];grp=d['g']
 x=np.stack(list(m.values()),1)
 _,t=np.unique(grp,return_inverse=True)
 rng=np.random.default_rng(9845)
 boot=rng.multinomial(t.max()+1,np.ones(t.max()+1)/(t.max()+1),3000).astype(float)
 labels=np.eye(18)[targets];count=np.zeros((t.max()+1,18))
 np.add.at(count,t,labels)
 total=boot@count
 keep=(total>0).all(1)
 boot=boot[keep];total=total[keep]
 rows=[];base=d['p'];wrong=base.argmax(1)!=targets
 def add(key,p):
    err=p.argmax(1)!=targets
    b=np.zeros_like(count)
    np.add.at(b,t,labels*(wrong.astype(int)-err.astype(int))[:,None])
    lo,hi=np.percentile(((boot@b)/total).mean(1)*100,[2.5,97.5])
    rows.append([key,score(targets,p),score(targets,p)-score(targets,base),lo,hi,log_loss(targets,p),sum(wrong&~err),sum(~wrong&err),p.max(1).mean(),len(fusion.queue(p,LABELS))])
 add('V10',base)
 for key,z in m.items():add(key,softmax(z,1))
 wts=[];p=np.zeros_like(base)
 for a,b in GroupKFold(5).split(t,groups=t):
    w=weights(x[a],targets[a],.05);wts.append(w)
    p[b]=softmax((x[b]*w[None,:,None]).sum(1),1)
 add('external fold regularized',p)
 print('weights',list(m),np.mean(wts,0).round(3))
 pd.DataFrame(wts,columns=list(m)).to_csv(O/'external_weights.csv',index=False)
 models={'all':dict(native=.65,q14v5=.10,q8v5=.10,Q=.25,N=.16,D=.05),'equal':dict(native=.70,Q=.22),'main':dict(native=.7,q8v5=.1,Q=.25,N=.16,D=.05),'light':dict(native=.7,Q=.25,N=.16,D=.05),'text':dict(native=.65,Q=.25,N=.3,D=.05),'native+N':dict(native=.85,N=.3),'Q+N':dict(Q=.34,N=.3)}
 for key,w in models.items():
    combine=lambda omit='':softmax(sum(v*m[k] for k,v in w.items() if k!=omit),1)
    add(key,combine())
    if key in ['main','light','all','text']:
        for k in w:add(key+' -'+k,combine(k))
 pd.DataFrame(rows,columns='model BA delta lo_pp hi_pp loss fixed hurt confidence gate'.split()).to_csv(O/'external.csv',index=False)
 print(pd.DataFrame(rows,columns='model BA delta lo_pp hi_pp loss fixed hurt confidence gate'.split()).iloc[:,[0,1,3,4,5,6,7,8]].round(3).to_string(index=False))
if __name__=='__main__':compare()
