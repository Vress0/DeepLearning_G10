"""Subsample whole prompts, maintain one holdout and refit every supervised block."""
import argparse
from pathlib import Path
import json
from hashlib import sha256
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as ba, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from inputs import HERE, PRIV, PUB, SEEDS, LEVELS, inputs, nested, validate_split, write, require, digest

# Protocol fixed before evaluating. Dense blocks use the same C as the pilot.
BLOCKS={'E02':['94'],'E03':['122'],'E05':['R'],'E06':['122','R'],'E07':['q'],
        'E08':['Q'],'E09':['q','Q'],'E10':['122','q'],'E11':['122','Q'],'E12':['122','q','Q']}
NAMES={'E01':'Word TF-IDF','E02':'Style 94','E03':'Style 122','E04':'Word TF-IDF + 122',
       'E05':'RoBERTa','E06':'RoBERTa + 122','E07':'1.5B','E08':'7B','E09':'1.5B + 7B',
       'E10':'122 + 1.5B','E11':'122 + 7B','E12':'122 + 1.5B + 7B',
       'E15':'Equal vote E04/E06/E12'}
MEMBERS=['E04','E06','E12']


def scale_train(x,t,v):
    x0=x[t]
    mu,sd=x0.mean(0),x0.std(0)
    keep=sd>1e-10
    def apply(i):
        return ((x[i][:,keep]-mu[keep])/sd[keep]).clip(-5,5)
    return apply(t),apply(v)


def text_block(text,t,v):
    vec=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',
                        min_df=2,max_features=12000,sublinear_tf=True)
    return vec.fit_transform(text[t]),vec.transform(text[v])


def matrices(ds,t,v,requested):
    stored={}
    def get(name):
        if name not in stored:
            start=perf_counter()
            if name=='text':
                a,b=text_block(ds.text,t,v)
            else:
                a,b=scale_train(ds.blocks[name],t,v)
                if name=='R':
                    a,b=a*np.sqrt(122/768),b*np.sqrt(122/768)
            stored[name]=a,b,perf_counter()-start
        return stored[name]
    for key in requested:
        if key=='E15':
            continue
        if key in ('E01','E04'):
            a,b,elapsed=get('text')
            if key=='E04':
                s,z,cost=get('122')
                weight=1/np.sqrt(s.shape[1])
                a,b=[sp.hstack((block,sp.csr_matrix(sty*weight)),format='csr')
                     for block,sty in [(a,s),(b,z)]]
                elapsed+=cost
            c=10.
        else:
            blocks=[get(name) for name in BLOCKS[key]]
            a,b=(np.column_stack([block[j] for block in blocks]) for j in (0,1))
            elapsed=sum(item[2] for item in blocks)
            c=.01
        yield key,a,b,c,elapsed


def run_models(ds,t,v,requested,train_y=None):
    y=ds.y[t] if train_y is None else train_y
    probs={}
    for key,a,b,c,prep in matrices(ds,t,v,requested):
        start=perf_counter()
        model=LogisticRegression(C=c,max_iter=1200,solver='lbfgs')
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model.fit(a,y)
        fit=perf_counter()-start
        require(np.array_equal(model.classes_,np.arange(18)),'class alignment')
        p=model.predict_proba(a)
        start=perf_counter()
        q=model.predict_proba(b)
        infer=perf_counter()-start
        probs[key]=(p,q)
        yield key,p,q,dict(features=a.shape[1],C=c,prep_s=prep,fit_s=fit,predict_s=infer)
    if 'E15' in requested:
        p=np.mean([probs[k][0] for k in MEMBERS],axis=0)
        start=perf_counter()
        q=np.mean([probs[k][1] for k in MEMBERS],axis=0)
        yield 'E15',p,q,dict(features=None,C=None,prep_s=0,fit_s=0,predict_s=perf_counter()-start)


def metrics(ds,t,v,p,q):
    require(np.isfinite(q).all() and np.allclose(q.sum(1),1),'invalid probabilities')
    tr=ba(ds.y[t],p.argmax(1))
    val=ba(ds.y[v],q.argmax(1))
    return dict(train=tr,valid=val,gap=tr-val,macro_f1=f1_score(ds.y[v],q.argmax(1),average='macro'))


def curve_fold(ds,fold,stamp):
    dest=PRIV/f'fold{fold}.npz'
    if dest.exists():
        with np.load(dest,allow_pickle=False) as old:
            if old['stamp'].item()==stamp:
                print('Reused',fold,flush=True)
                return
    start=perf_counter()
    records,ids,full=[],[],{}
    for seed,n,t,v in nested(ds,fold):
        ids.append(dict(fold=fold,seed=seed,prompts=n,selected=sorted(set(ds.groups[t])),
                        validation=sorted(set(ds.groups[v]))))
        for name,p,q,timing in run_models(ds,t,v,NAMES):
            records.append(dict(model=name,fold=fold,seed=seed,prompts=n,pct=round(n/1.2),
                                rows=len(t),valid_rows=len(v),**metrics(ds,t,v,p,q),**timing))
            if n==120:
                full[name]=q
        print(f'fold {fold} seed {seed} n {n} elapsed {perf_counter()-start:.1f}s',flush=True)
    PRIV.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,stamp=stamp,records=json.dumps(records),manifest=json.dumps(ids),
                        labels=ds.labels.astype(str),ids=ds.d.id.iloc[v].to_numpy(str),**full)
    tmp.replace(dest)


def collect(ds,stamp):
    records,manifest=[],[]
    oof={k:np.full((len(ds.d),18),np.nan) for k in NAMES}
    for f in range(5):
        idx=ds.d.index[ds.d.fold==f]
        with np.load(PRIV/f'fold{f}.npz',allow_pickle=False) as row:
            require(row['stamp'].item()==stamp and np.array_equal(row['ids'],ds.d.id.iloc[idx])
                    and np.array_equal(row['labels'],ds.labels),'stale results')
            records.extend(json.loads(row['records'].item()))
            manifest.extend(json.loads(row['manifest'].item()))
            for k in NAMES:
                oof[k][idx]=row[k]
    table=pd.DataFrame(records)
    require(len(table)==80*len(NAMES) and all(np.isfinite(a).all() for a in oof.values()),'incomplete')
    (PRIV/'splits.json').write_text(json.dumps(manifest,indent=1))
    write(table,PUB/'learning_runs.csv')
    per=table.groupby(['model','prompts','fold'])[['train','valid','gap','macro_f1','rows']].mean()
    overall=per.groupby(['model','prompts']).agg(train=('train','mean'),valid=('valid','mean'),
           sd_folds=('valid','std'),gap=('gap','mean'),macro_f1=('macro_f1','mean'),mean_rows=('rows','mean'))
    within=table.groupby(['model','prompts','fold']).valid.std().groupby(level=[0,1]).mean()
    overall['mean_seed_sd']=within
    write(overall,PUB/'learning_summary.csv',index=True)
    change=per.xs(120,level='prompts').valid-per.xs(96,level='prompts').valid
    diff=change.unstack()*100
    diff.columns=[f'fold_{i}_pp' for i in range(5)]
    diff['mean_pp']=diff.mean(axis=1)
    diff['positive_folds']=(change>0).groupby('model').sum()
    write(diff,PUB/'marginal_80_100.csv',index=True)
    np.savez_compressed(PRIV/'oof.npz',ids=ds.d.id.to_numpy(str),labels=ds.labels.astype(str),**oof)
    print(overall.valid.unstack().round(4))


def designs(ds,fold,seed):
    """Same class exposure, two different prompt coverages."""
    rng=np.random.default_rng(seed)
    frame=ds.d[ds.d.fold!=fold].pivot(index='prompt_id',columns='model',values='id').loc[:,ds.labels]
    narrow=frame.dropna().sample(n=60,random_state=rng)
    wide=frame.sample(frac=1,random_state=rng).to_numpy()
    chosen=[]
    for i in range(0,120,2):
        for attempt in range(100):
            order=rng.permutation(18)
            pair=[*wide[i,order[:9]],*wide[i+1,order[9:]]]
            if not pd.isna(pair).any():
                break
        else:
            raise ValueError('Could not construct complementary halves')
        chosen.extend(pair)
    for name,ids in [('60x18',narrow.to_numpy().ravel()),('120x9',chosen)]:
        t=pd.Index(ds.d.id).get_indexer(ids)
        require(t.min()>=0 and len(t)==1080 and len(set(t))==1080
                and (np.bincount(ds.y[t])==60).all(),'unbalanced design')
        yield name,t


def diagnostics(ds):
    records=[]
    fixed=['E03','E06','E10','E12']
    def trial(name,seed,f,t,v,models,shuffle=False):
        validate_split(ds,t,v,disjoint=name!='StratifiedKFold')
        overlap=len(set(ds.groups[t])&set(ds.groups[v]))
        yy=np.random.default_rng(seed+f*1000).permutation(ds.y[t]) if shuffle else None
        for key,p,q,tm in run_models(ds,t,v,models,train_y=yy):
            records.append(dict(split=name,seed=seed,fold=f,model=key,rows=len(t),overlap=overlap,
                                valid=ba(ds.y[v],q.argmax(1)),macro_f1=f1_score(ds.y[v],q.argmax(1),average='macro')))
    for seed in SEEDS:
        sk=StratifiedKFold(5,shuffle=True,random_state=seed)
        for f,(t,v) in enumerate(sk.split(ds.text,ds.y)):
            trial('StratifiedKFold',seed,f,t,v,fixed)
    for f,(t,v) in enumerate(GroupKFold(5).split(ds.text,ds.y,ds.groups)):
        trial('GroupKFold',0,f,t,v,fixed)
    for f in range(5):
        t,v=np.flatnonzero(ds.d.fold!=f),np.flatnonzero(ds.d.fold==f)
        for seed in SEEDS:
            for name,rows in designs(ds,f,seed):
                trial(name,seed,f,rows,v,fixed)
            trial('permuted_train',seed,f,t,v,fixed,True)
    report=pd.DataFrame(records)
    shared=pd.read_csv(PUB/'learning_runs.csv').query('prompts == 120 and model in @fixed').copy()
    shared['split']='shared'
    shared['overlap']=0
    report=pd.concat([report,shared[report.columns]],ignore_index=True)
    write(report,PUB/'diagnostics.csv')
    print(report.groupby(['split','model']).valid.mean().unstack().round(4))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,choices=range(5))
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    ds=inputs()
    stamp=sha256(''.join(digest(p) for p in ds.files+[Path(__file__),HERE/'analysis/inputs.py']).encode()).hexdigest()
    if not args.collect:
        for fold in (range(5) if args.fold is None else [args.fold]):
            curve_fold(ds,fold,stamp)
    if args.fold is None:
        collect(ds,stamp)
        diagnostics(ds)
