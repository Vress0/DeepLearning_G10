"""Verified, licensed upstream pretraining with entire groups excluded for overlap."""
from reader_sources13 import marks
from common13 import *
def run():
    route=pd.read_parquet(P/'routes.parquet')
    raw=pd.read_parquet(OLD/'data/23/ntl_open_pool.parquet',columns=['text','model','id','prompt_group'])
    assert (raw.id==route.id).all() and (raw.model==route.model).all()
    assert not route.loc[route.kept,'flag_gemini37_routing_risk'].any()
    mask=route.kept&route.status.eq('checked')&route.source_license.isin(['Attribution 4.0 International (CC BY 4.0)','CC BY 4.0','CC0-1.0','CC0'])
    blocked='adisak|lxdlxdlxd|zeminglii|ystsuji'
    reject=route.source_dataset.str.contains(blocked,na=True)|route.also_in.astype(str).str.contains(blocked,na=False)
    valid=mask&~reject&raw.prompt_group.fillna('').ne('')
    cols=['source_license','source_dataset','gen_served_model','gen_route']
    picked=raw[valid].join(route.loc[valid,cols]).copy()
    tr=pd.read_csv(D/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False)
    ext=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False)
    extra=pd.read_parquet(P/'reader-external.parquet')
    ban=set()
    for t in list(tr.text)+list(ext.text)+list(extra.text):ban.update(marks(t))
    near=picked.text.map(lambda t:not ban.isdisjoint(marks(t)))
    bad=set(picked.prompt_group[near]);blocked_ids=set(raw.prompt_group[reject])
    picked=picked.loc[~picked.prompt_group.isin(bad|blocked_ids)]
    # Avoid assigning a single repeated group/model 2 votes, and split whole documents only.
    picked=picked.sample(frac=1,random_state=8845).drop_duplicates(['prompt_group','model'])
    picked=picked.groupby('model',group_keys=False).head(3000).reset_index(drop=True)
    assert picked.text.is_unique and set(picked.model)==set(tr.model)
    assert not (set(picked.text)&(set(tr.text)|set(ext.text)|set(extra.text)))
    print('eligible',valid.sum(),'near groups',len(bad),'kept',len(picked),'prompts',picked.prompt_group.nunique())
    print(picked.groupby('model').size())
    res=picked.groupby(['source_dataset','source_license','model']).size().rename('rows').reset_index()
    res.to_csv(O/'pretrain-sources.csv',index=False)
    picked.to_parquet(P/'pretrain.tmp.parquet',index=False)
    (P/'pretrain.tmp.parquet').replace(P/'pretrain.parquet')
if __name__=='__main__':run()
