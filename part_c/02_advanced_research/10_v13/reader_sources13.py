"""Check transfer outside the five training folds using public inputs only."""
from common13 import *
from auditdata import canonical
from pool import key
def public():
 for name,glob,label,model,group in [('adisak','name-that-llm-generated*/*.parquet','model','served_model','prompt_id'),('zeminglii','ntl-own-exact-*/passages.csv','model','model_seen','prompt_canon'),('synth','ntl-synth-gen*/generations.csv','label','returned_model','pid')]:
    f=next((P/'assets').glob(glob))
    t=pd.read_parquet(f) if f.suffix=='.parquet' else pd.read_csv(f,dtype=str,keep_default_na=False)
    valid=t[label]==t[model].fillna('').map(canonical)
    if 'possible_reroute_to_gemini_3_8' in t:valid&=~t.possible_reroute_to_gemini_3_8
    a=t.loc[valid,[label,'text',group]].copy();a.columns=['model','text','topic']
    print(name,len(a),a.topic.nunique(),a.model.nunique(),a.model.value_counts().sort_values().head(3).to_dict(),a.groupby('topic').size().quantile([.25,.5,.75]).tolist())
    yield name,a,f
import hashlib
def marks(t):
    v=t.casefold()
    return [hashlib.blake2b(b.encode(),digest_size=12).digest() for b in [key(t)[:150],*(v[i:i+90] for i in range(0,len(v)-89,30))]]
def select_sources():
    tr=pd.read_csv(D/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False)
    ext=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False)
    ban=set().union(*(marks(t) for t in list(tr.text)+list(ext.text)))
    rng=np.random.default_rng(534772);result=[];summary=[]
    for tag,df,f in public():
        meta=json.loads((f.parent/'dataset-metadata.json').read_text())['info']
        assert 'CC BY 4.0' in meta['licenses'][0]['name']
        flags=df.text.map(lambda x:not ban.isdisjoint(marks(x)))
        df0=df.loc[~df.topic.isin(df.topic[flags])].drop_duplicates(['topic','model'])
        df0=df0[~df0.text.duplicated(keep=False)]
        assert set(df0.model)<=set(tr.model)
        groups=list(df0.groupby('topic').indices.values())
        rng.shuffle(groups);pieces=[[]]
        for ids in groups:
            limit=int(rng.choice([1,2,3,5,5]))
            chosen=rng.permutation(ids)[:limit]
            if len(pieces[-1])+len(chosen)>4000:
                if len(pieces)>=5:break
                pieces.append([])
            pieces[-1].extend(chosen)
        used=0
        for j,ix in enumerate(pieces):
            b=df0.iloc[rng.permutation(ix)].copy()
            b['source']=tag;b['batch']=tag+'-'+str(j);b['source_index']=b.index
            result.append(b);used+=len(b)
        summary.append([tag,len(df),len(df0),used,len(pieces),sha(f),meta['ownerUser']+'/'+meta['datasetSlug']])
        for t in df0.text:ban.update(marks(t))
    save('reader-sources',summary,'source verified after_filter sample batches sha upstream')
    allrows=pd.concat(result,ignore_index=True)
    assert not allrows.text.duplicated().any()
    print(allrows.groupby('batch').agg(n=('model','size'),classes=('model','nunique'),topics=('topic','nunique')))
    allrows.to_parquet(P/'reader-external.tmp.parquet',index=False)
    (P/'reader-external.tmp.parquet').replace(P/'reader-external.parquet')
if __name__=='__main__':select_sources()
