"""End-to-end checks of the actual study artefacts and additional negative controls."""
import json
from importlib.metadata import version
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from inputs import PRIV, PUB, LAB, ROOT, HERE, CP3, SEEDS, inputs, nested, write, require, digest
from curves import run_models, ba
from extended import BLOCKS,EXTRA
from replay import cluster, OLD
from matching import match_probabilities
from joint import scale

def check_manifest(ds):
    plans=json.loads((PRIV/'splits.json').read_text())
    expected={}
    for f in range(5):
        for seed,n,t,v in nested(ds,f):
            expected[f,seed,n]=(set(ds.groups[t]),set(ds.groups[v]),len(t),len(v))
    require(len(plans)==len(expected)==80,'nested manifest count')
    scores=pd.read_csv(PUB/'all_learning_runs.csv')
    require(len(scores)==1200 and scores.model.nunique()==15,'curve rows')
    seen=set()
    for row in plans:
        key=(row['fold'],row['seed'],row['prompts'])
        t,v,nt,nv=expected[key]
        require(key not in seen and set(row['selected'])==t and set(row['validation'])==v,'sampling manifest')
        seen.add(key)
        cells=scores[(scores.fold==key[0])&(scores.seed==key[1])&(scores.prompts==key[2])]
        require(set(cells.model)==set(scores.model) and len(cells)==15 and
                (cells.rows==nt).all() and (cells.valid_rows==nv).all(),'unmatched curves')
    np.testing.assert_allclose(scores.train-scores.valid,scores.gap,atol=2e-9)
    return len(expected)


def controls(ds):
    BLOCKS.update(EXTRA)
    rows=[]
    assigned=np.full(len(ds.d),-1)
    hasher=HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,stop_words='english')
    for f,(_,j) in enumerate(GroupKFold(5).split(ds.text,ds.y,ds.groups)):
        assigned[j]=f
    ari=adjusted_rand_score(ds.d.fold,assigned)
    for f,g in ds.d.groupby('fold'):
        t=np.flatnonzero(ds.d.fold!=f)
        v=g.index.to_numpy()
        transform=TfidfTransformer(sublinear_tf=True).fit(hasher.transform(ds.text[t]))
        groups=cluster(transform.transform(hasher.transform(ds.text[v])))
        for seed in SEEDS:
            shuffled=np.random.default_rng(seed+f*1000).permutation(ds.y[t])
            _,_,q,_=next(run_models(ds,t,v,['Rq'],train_y=shuffled))
            p=match_probabilities(scale(np.log(q.clip(1e-12))),groups)
            rows.append(dict(fold=f,seed=seed,Rq=ba(ds.y[v],q.argmax(1)),Rq_match=ba(ds.y[v],p.argmax(1))))
    frame=pd.DataFrame(rows)
    write(frame,PUB/'random_label_extra.csv')
    return ari,frame[['Rq','Rq_match']].mean().to_dict()


def adjusted():
    tab=pd.read_csv(PUB/'effects.csv',index_col='feature')
    # Marginal adjusted R^2 for separate one-factor fits. Do not sum as components.
    for factor,levels in [('prompt',149),('model',18)]:
        tab['adj_'+factor]=1-(1-tab['eta_'+factor])*(149*18-1)/(149*18-levels)
    write(tab[['eta_prompt','eta_model','adj_prompt','adj_model']],PUB/'adjusted_effects.csv',True)
    return tab.iloc[:131].dropna(subset=['eta_model'])


def main():
    ds=inputs()
    expected=check_manifest(ds)
    ari,ctrl=controls(ds)
    adj=adjusted()
    old=pd.read_csv(ROOT/'part_a/checkpoint3/final_summary/model_summary.csv')
    write(old,PUB/'checkpoint3_inventory.csv')
    legacy_paths=[CP3/'cache/oof_stacking.csv',CP3/'cache/oof_proba_S3_soft_vote.npy',
        LAB/'local/g10_external.npz',LAB/'local/pool_v1.parquet',OLD/'predictions.csv',OLD/'folds.csv',
        LAB/'local/v5model/tokenizer.json',LAB/'local/v5model/config.json',LAB/'06_kaggle_submission/notebooks/g10_v8_matching.ipynb']
    shas=pd.read_csv(PUB/'source_checksums.csv')
    for r in shas.itertuples():
        require(digest(ROOT/r.path)==r.sha256,'input changed '+r.path)
    write(pd.DataFrame([dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in legacy_paths]),
          PUB/'historical_checksums.csv')
    trace=[]
    ids=[]
    for file in (PRIV/'traces').glob('*.npz'):
        with np.load(file) as pack:
            trace.append(str(pack['signature']))
            ids.extend(pack['ids'].tolist())
    signatures=set(trace)
    if len(signatures)==1:
        require(len(trace)==43 and len(set(ids))==len(ids)==len(ds.y),'trace count')
    report=dict(train_rows=len(ds.d),training_prompts=ds.d.prompt_id.nunique(),classes=len(ds.labels),
             disjoint_outer_folds=5,nested_splits=expected,curve_records=expected*15,
             stratified_group_vs_group_ari=ari,permuted_ba=ctrl,nonconstant_style=len(adj),
             raw_prompt_dominant=int((adj.eta_prompt>adj.eta_model).sum()),
             adjusted_prompt_dominant=int((adj.adj_prompt>adj.adj_model).sum()),
             token_signatures=sorted(signatures),platform=platform.machine(),python=sys.version.split()[0],
             packages={name:version(name) for name in ['numpy','pandas','scipy','scikit-learn',
                 'torch','transformers','tokenizers','pyarrow','matplotlib','pytest']})
    (PUB/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
