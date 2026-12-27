"""Only sampling and evaluation have access to true groups and labels."""
import numpy as np,pandas as pd
MODES=['one','two','three','five','full','mixed','skew','absent']
def sample(seed,mode,groups,y,classes):
    rng=np.random.default_rng(seed)
    probs=np.exp(np.linspace(-1.8,1.8,18)[rng.permutation(18)])
    families=np.array([x.split('-')[0] for x in classes])
    for retry in range(500):
        batch=[]
        for g in np.unique(groups):
            a=np.where(groups==g)[0]
            if mode in MODES[:5]: k=[1,2,3,5,18][MODES.index(mode)]
            else:k=int(rng.choice([1,2,3,4,5,7,10]))
            if mode=='absent':
                omit=rng.choice(['claude','gpt','gemini','glm'])
                a=a[families[y[a]]!=omit]
            if mode=='skew':
                w=probs[y[a]]
                batch.extend(rng.choice(a,min(k,len(a)),p=w/w.sum(),replace=False))
            else:batch.extend(rng.permutation(a)[:k])
        if np.unique(y[batch]).size==18:return rng.permutation(batch),retry
    raise ValueError('insufficient coverage')
def blinded(ix,text,rng):
    return pd.DataFrame({'id':[f'{z:016x}' for z in rng.integers(0,2**63-1,len(ix))],'text':text[ix]})
