"""Separate likelihood depth effects and representation contributions on the common outer split."""
import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
import study as s
from study import record,log
from round2 import cached,stackfit,features

def candidates(views):
    # Cross-fit each expert once per split. Each row is used for calibration only within outer train.
    start=time.monotonic()
    sets={'all':[0,1,2,3,4],'noGLM':[0,2,3,4],'noD':[0,1,2,4],'noExt':[1,2,3,4],
          'noNew':[0,1,2],'oldWithD':[0,1,2,3],'noSemantic':[0,1,4]}
    outputs={k:np.zeros_like(s.baseline) for k in [*sets,'calibrated','centered','calNoD']}
    stats=[]
    for fold,(t,v) in enumerate(s.split):
        inner=np.zeros((len(t),len(views),18));coverage=np.zeros(len(t))
        for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
            assert not set(s.groups[t[a]])&set(s.groups[t[b]])
            for j,x in enumerate(views):inner[b,j]=stackfit(x,s.y,t[a],t[b])
            coverage[b]+=1
        assert (coverage==1).all()
        y=s.y[t]
        outer=np.stack([stackfit(x,s.y,t,v) for x in views],1)
        recalls=np.stack([((inner[y==c].argmax(2)==c).sum(0)+4)/((y==c).sum()+8) for c in range(18)],1)
        factors=[]
        for i in range(len(views)):
            logs=log(inner[:,i])
            factors.append(min([.25,.5,.75,1.,1.5,2.],key=lambda f:log_loss(y,softmax(logs*f,1))))
        stats.append([fold,*factors])
        for key,keep in sets.items():
            outputs[key][v]=softmax((log(outer[:,keep])*softmax(6*recalls[keep],0)).sum(1),1)
        w=softmax(6*recalls,0)
        raw=log(outer)
        outputs['calibrated'][v]=softmax((w*raw*np.array(factors)[None,:,None]).sum(1),1)
        keep=sets['noD']
        outputs['calNoD'][v]=softmax((softmax(6*recalls[keep],0)*raw[:,keep]*np.array(factors)[None,keep,None]).sum(1),1)
        outputs['centered'][v]=softmax((w*(raw-raw.mean(2,keepdims=True))).sum(1),1)
    np.testing.assert_allclose(outputs['noNew'],cached('N06'),atol=1e-6)
    pd.DataFrame(stats,columns=['fold','external','GLM','style','D','aux']).to_csv(s.OUT/'temperatures.csv',index=False)
    total=time.monotonic()-start
    for i,k in enumerate(['all','noGLM','noD','noExt','oldWithD','noSemantic','calibrated','centered']):
        record('W1'+str(i),'nested '+k,lambda:outputs[k],'N06' if i in [0,4] else 'W10','G10 nested',params='outer5 inner3 shared elapsed',cost=total)
    record('W20','calibrated without D',lambda:outputs['calNoD'],'W16','G10 nested',cost=total)
    record('W18','all matched',lambda:s.sets(log(outputs['all']),'strict'),'D20','G10 full panel')
    record('W19','new matched plus V9',lambda:(cached('W18')+s.baseline)/2,'D23','G10 full panel')
def run():
    s.setup()
    if (s.O/'W20.npz').exists():return
    extra=[]
    for j,n in enumerate([160,224,256,320,512]):
        folder=next(s.A.glob('ntl-pb*/pb115_L'+str(n)+'_low'))
        mat=[]
        for fname in ['flash','glm53']:
            x=s.table(folder/(fname+'_features.csv'));mat.append(x.to_numpy(float))
        z=np.column_stack(mat)
        assert np.isfinite(z).all()
        record('W0'+str(j),'GLM pair depth '+str(n),lambda:s.dense(z),'W00' if j else 'L03',params='Low prefix')
    token=s.table(folder/'paired_token_features.csv').to_numpy(float)
    combo=np.column_stack([z,token])
    record('W05','GLM paired high entropy',lambda:s.dense(combo),'W04')
    for model in ['gemma12b','llama8b','q35_2b']:
        extra.append(s.table(next(s.A.glob('ntl-reference*/'+model+'_features.csv'))).to_numpy(float))
    assert np.isfinite(np.column_stack(extra)).all()
    record('W06','reference trio',lambda:s.dense(np.column_stack(extra)),'L05')
    record('W07','paired + reference trio',lambda:s.dense(np.column_stack([combo,*extra])),'W05')
    inputs=features()
    with np.load(next(s.P.glob('roberta-base-*.npz'))) as blob:
        assert np.array_equal(blob['ids'],s.data.id)
        rb=blob['z'][:,2]
    de=np.load(next(s.P.glob('D_rebuilt/*/matrix.npy')))
    inputs.extend([de,np.column_stack([*extra,rb])])
    candidates(inputs)
if __name__=='__main__':run()
