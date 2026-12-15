"""Read-only inputs for the G10 prompt-distribution study."""
from pathlib import Path
import sys
import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
LAB, C, ROOT = HERE.parents[:3]
sys.path.insert(0,str(LAB))
from evaluate import load_s3, CP3
from evaluate_v5 import read_features, COLS
from evaluate_team import read_job

PUB, PRIV = HERE/'results', HERE/'private'
SEEDS = (42,137,2026)
LEVELS = (12,24,48,72,96,120)
RAW = C/'name-that-llm/train.csv'
CP2 = C/'01_stylometry_and_fusion/CP2'
EMB = CP2/'C_transformer_fusion/embeddings'
STYLE = CP2/'C_checkpoint2_feature_engineering/results'
SHARED = CP3/'fold_source/shared_prompt_folds.csv'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def align(frame,ids):
    require(frame.id.is_unique and set(frame.id)==set(ids),'ID mismatch or duplicate')
    return frame.set_index('id').loc[ids]


def write(df,path,index=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    df.to_csv(tmp,index=index,float_format='%.10g')
    tmp.replace(path)


def expand(raw,defs):
    # The three CP2 nominal types have a fixed schema even on the smallest subsets.
    values = {}
    for row in defs.itertuples():
        x=raw[row.feature]
        if row.type.startswith('nominal'):
            for k,name in enumerate(['none','a_only','b_only','mixed']):
                values[f'{row.feature}={name}']=(x==k).astype(float)
        else:
            values[row.feature]=x.astype(float)
    return pd.DataFrame(values)


def inputs():
    files=[RAW,SHARED,EMB/'ids.csv',EMB/'roberta_base_meanpool.npy',
           CP2/'C_integration_kit/outputs/stylo_vectors/raw_stylo_features.csv',
           STYLE/'document_features_cp2.csv',STYLE/'feature_definitions_cp2.csv',
           LAB/'local/g10_qwen_features.csv', LAB/'local/g10_Qwen7B.csv',
           LAB/'local/g10_texts.csv']
    require(digest(RAW)=='40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707','train.csv changed')
    cfg=json.loads((CP3/'results/fusion/run_config.json').read_text())
    require(digest(SHARED)=='8c6ae79c30ca76a12bd1ecebab1a521299d9469c8e35d517d673a87aefab62aa','shared fold changed')
    d,labels,p3=load_s3()
    require(len(d)==2699 and d.id.is_unique and d.prompt_id.nunique()==150 and len(labels)==18,'shape')
    require(not d.duplicated(['prompt_id','model']).any(),'duplicated cell')
    require(set(d.fold)==set(range(5)) and d.groupby('prompt_id').fold.nunique().max()==1,'split')
    y=pd.Index(labels).get_indexer(d.model)
    require(set(y)==set(range(18)),'class order')
    def get(path):
        return align(pd.read_csv(path,dtype={'id':str}), d.id)
    raw=get(files[4])
    cp2=get(files[5])
    require(np.array_equal(cp2.model,d.model) and np.array_equal(cp2.prompt_id,d.prompt_id),'CP2 row alignment')
    np.testing.assert_allclose(raw,cp2[raw.columns],atol=1e-6)
    defs=pd.read_csv(files[6])
    require(len(defs)==122 and set(defs.feature)==set(raw.columns) and sum(defs.source=='CP1')==94,'feature definitions')
    x=expand(raw,defs)
    cp1=expand(raw,defs.loc[defs.source=='CP1'])
    emb=np.load(files[3],allow_pickle=False)
    require(sha256(emb.tobytes()).hexdigest()==cfg['embedding']['sha256'],'RoBERTa array hash')
    emb_ids=pd.read_csv(files[2]).id
    require(emb_ids.is_unique and set(emb_ids)==set(d.id) and emb.shape==(len(d),768),'RoBERTa ids')
    emb=emb[pd.Index(emb_ids).get_indexer(d.id)].astype(float)
    require(np.array_equal(get(files[9]).text,d.text),'Qwen text mismatch')
    q=read_features(files[7],d.id)
    job,large=read_job(files[8],d.id)
    require(job=='Qwen7B','7B job')
    blocks={'94':cp1.to_numpy(),'122':x.to_numpy(),'R':emb,'q':q,'Q':large}
    require(all(np.isfinite(arr).all() for arr in blocks.values()),'nonfinite features')
    return SimpleNamespace(d=d,y=y,labels=labels,groups=d.prompt_id.to_numpy(),text=d.text.to_numpy(),
        blocks=blocks,raw=raw,defs=defs,expanded=x,p3=p3,files=files)


def validate_split(ds,t,v,disjoint=True):
    require(set(t).isdisjoint(v) and len(t)==len(set(t)) and len(v)==len(set(v)),'row overlap')
    if disjoint:
        require(set(ds.groups[t]).isdisjoint(ds.groups[v]),'prompt overlap')
    require(set(ds.y[t])==set(ds.y[v])==set(range(18)),'missing labels')


def nested(ds,fold):
    tr=ds.d.fold.to_numpy()!=fold
    v=np.flatnonzero(~tr)
    available=sorted(set(ds.groups[tr]))
    require(len(available)==120 and len(set(ds.groups[v]))==30,'prompt counts')
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(available)
        previous=set()
        for n in LEVELS:
            t=np.flatnonzero(np.isin(ds.groups,order[:n]))
            validate_split(ds,t,v)
            require(previous<set(t) and tr[t].all(),'nested samples')
            previous=set(t)
            if n==120:
                require(np.array_equal(t,np.flatnonzero(tr)),'full mismatch')
                if seed!=SEEDS[0]:
                    continue
            yield seed,n,t,v
