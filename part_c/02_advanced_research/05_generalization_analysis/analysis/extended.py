"""One fixed extension protocol. Inner prompt folds fit the nonnegative log pool."""
import argparse
import json
from time import perf_counter
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from sklearn.model_selection import GroupKFold

from inputs import HERE, PRIV, PUB, inputs, nested, require, write, validate_split, digest
from distribution import features
from curves import BLOCKS, NAMES, MEMBERS, run_models, metrics, ba

EXTRA={
    'E13':['new'], 'E14':['122','R','q','new'],
    'R94':['94','R'], 'Rq':['122','R','q'], 'Rq7':['122','R','q','Q'],
    'MPS6':['MPS'], 'MPS43':['MPS','new'], 'E10_plus':['122','q','new'],
    'Diff':['122','q','Q','diff'], 'StylePlus':['122','style_extra'],
    'RStylePlus':['122','R','style_extra'], 'RNew':['122','R','new'],
    'AllStyle':['122','R','q','new','style_extra']
}
INNER=MEMBERS+['E14']


def mix(x,weights):
    return softmax(np.einsum('nck,k->nc',x,weights),axis=1)


def log_stack(p):
    return np.stack([np.log(p[k].clip(1e-12)) for k in INNER],axis=-1)


def learn_weights(ds,t):
    # Inner OOF scores are regenerated, never indexed from outer OOF arrays.
    z=np.full((len(t),18,len(INNER)),np.nan)
    for fit,hold in GroupKFold(4).split(t,ds.y[t],ds.groups[t]):
        a,b=t[fit],t[hold]
        validate_split(ds,a,b)
        p={name:q for name,_,q,_ in run_models(ds,a,b,INNER)}
        z[hold]=log_stack(p)
    require(np.isfinite(z).all(),'inner score coverage')
    truth=ds.y[t]
    def loss(w):
        raw=np.einsum('nck,k->nc',z,w)
        nll=logsumexp(raw,axis=1)-raw[np.arange(len(t)),truth]
        return nll.mean()+.01*(w@w)
    opt=minimize(loss,np.full(len(INNER),1/len(INNER)),bounds=[(0,5)]*len(INNER),method='L-BFGS-B')
    require(opt.success,'inner log pool failure')
    return opt.x


def extend(ds,fold):
    BLOCKS.update(EXTRA)
    features(ds)
    target=PRIV/f'extension{fold}.npz'
    files=ds.files+[PRIV/'new_tokens.csv', PRIV/'token_controls.csv', PRIV/f'fold{fold}.npz',
                    HERE/'analysis/extended.py', HERE/'analysis/curves.py', HERE/'analysis/inputs.py', HERE/'analysis/distribution.py']
    stamp=sha256(''.join(digest(p) for p in files).encode()).hexdigest()
    if target.exists():
        with np.load(target) as old:
            if str(old['stamp'])==stamp:
                print('Reused extension',fold)
                return
    out={}
    rows=[]
    for seed,n,t,v in nested(ds,fold):
        keys=EXTRA if n==120 else ['E14','Rq']
        for key,p,q,timing in run_models(ds,t,v,keys):
            rows.append(dict(model=key,fold=fold,seed=seed,prompts=n,pct=round(n/1.2),rows=len(t),
                             valid_rows=len(v),**metrics(ds,t,v,p,q),**timing))
            if n==120:
                out[key]=q
    t=np.flatnonzero(ds.d.fold!=fold)
    with np.load(PRIV/f'fold{fold}.npz') as old:
        require(np.array_equal(old['ids'],ds.d.id.iloc[v]),'curve fold mismatch')
        source={k:old[k] for k in MEMBERS}
    source.update(out)
    start=perf_counter()
    w=learn_weights(ds,t)
    inner=perf_counter()-start
    start=perf_counter()
    out['Nested']=mix(log_stack(source),w)
    inference=perf_counter()-start
    tmp=target.with_suffix('.partial.npz')
    np.savez_compressed(tmp,stamp=stamp,ids=ds.d.id.iloc[v].to_numpy(str),weights=w,
                        inner=inner,inference=inference,rows=json.dumps(rows),**out)
    tmp.replace(target)
    print('Extended',fold,w)


def collect(ds):
    pp={k:np.full((len(ds.d),18),np.nan) for k in [*EXTRA,'Nested']}
    rows,weights=[],[]
    for f in range(5):
        idx=np.flatnonzero(ds.d.fold==f)
        with np.load(PRIV/f'extension{f}.npz') as pack:
            require(np.array_equal(pack['ids'],ds.d.id.iloc[idx]),'extension ID mismatch')
            rows.extend(json.loads(str(pack['rows'])))
            weights.append(dict(fold=f,inner_fit_s=float(pack['inner']),predict_s=float(pack['inference']),
                                **dict(zip(INNER,pack['weights']))))
            for k in pp:
                pp[k][idx]=pack[k]
    require(all(np.isfinite(x).all() for x in pp.values()),'extension coverage')
    np.savez_compressed(PRIV/'extended_oof.npz',ids=ds.d.id.to_numpy(str),labels=ds.labels.astype(str),**pp)
    write(pd.DataFrame(weights),PUB/'nested_weights.csv')
    table=pd.DataFrame(rows)
    write(table,PUB/'extended_runs.csv')
    print(table.groupby(['model','prompts']).valid.mean().round(5))
    print('Nested pooled',ba(ds.y,pp['Nested'].argmax(1)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,choices=range(5))
    p.add_argument('--collect',action='store_true')
    args=p.parse_args()
    ds=inputs()
    if not args.collect:
        for f in ([args.fold] if args.fold is not None else range(5)):
            extend(ds,f)
    if args.fold is None:
        collect(ds)
