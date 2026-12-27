from common13 import *
from pool import key
import re
def canonical(v):
 v=v.casefold().split('/')[-1].replace('opus-4.','opus-4-')
 return re.sub('-(20[0-9]{2}-?[01][0-9]-?[0-3][0-9])$','',v)
def status(a,b,flag):
 name=canonical(b)
 if flag:return 'risk'
 if not name:return 'unknown'
 if name==a or (a=='qwen3.8-max' and name=='qwen3.8-max-prime'):return 'checked'
 if name in labels:return 'contradiction'
 return 'unknown'
def run():
 global labels
 labels=set(old('reference')['labels']);src=OLD/'data/23/ntl_open_pool.parquet'
 assert sha(src)==json.load(open(W/'results/open_pool.json'))[1]['sha256']
 cols='text model prompt_group source_dataset source_license flag_near_train_prompt flag_train_prompt_regen flag_gemini37_routing_risk flag_kb_proxy_after_ruling gen_served_model'.split()
 d=pd.read_parquet(src,columns=cols+['id','gen_route','gen_date','n_sources','also_in'])
 t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),keep_default_na=False,dtype=str)
 tr=pd.read_csv(D/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False)
 ban=set(t.text.map(key))|set(tr.text.map(key))
 k=d.text.map(key);same=k.isin(ban)|k.str[:150].isin({a[:150] for a in ban})
 drop=same|d.filter(regex='^flag_').any(axis=1)
 mismatch=np.array([bool(a) and b not in a for a,b in zip(d.gen_served_model,d.model)])
 omit=d.prompt_group.isin(d.prompt_group[drop].dropna().loc[lambda t:t!=''])
 keep=~(drop|mismatch|omit|k.duplicated())&d.model.isin(labels)
 u=d.loc[keep].sample(frac=1,random_state=542).reset_index(drop=True)
 assert u[cols].equals(pd.read_parquet(D/'v23.parquet'))
 d['kept']=keep;d['status']=[status(a,b,f) for a,b,f in zip(d.model,d.gen_served_model,d.flag_gemini37_routing_risk)]
 d['requested']='unknown'
 d['raw_time']='';d['confirmed_source']=False
 focus=['gemini-3.7-flash','gemini-3.8-flash'];rows=[]
 for pattern,model,served in [('ntl-gem*/generations.csv','model','model_version'),('ntl-vert*/ntl_alp_generations.csv','label','returned_model')]:
    f=next((P/'assets').glob(pattern));r=pd.read_csv(f,dtype=str,keep_default_na=False)
    r=r[r[model].isin(focus)].copy();r['key']=r.text.map(key)
    idx=d.index[keep&d.model.isin(focus)&d.source_dataset.str.endswith('/'+f.parent.name)]
    raw=r.drop_duplicates('key').set_index('key').reindex(k[idx])
    assert np.array_equal(d.model[idx],raw[model]) and np.array_equal(d.gen_served_model[idx],raw[served])
    d.loc[idx,'requested']=raw[model].values;d.loc[idx,'raw_time']=raw.timestamp.values;d.loc[idx,'confirmed_source']=True
    pairs=d.loc[idx].pivot_table(index='prompt_group',columns='model',values='id',aggfunc='first').dropna()
    rows.append([f.parent.name,sha(f),len(idx),len(pairs),raw.timestamp.min(),raw.timestamp.max(),(raw[model]!=raw[served]).sum(),(d.n_sources[idx]>1).sum()])
 print(save('pair-audit',rows,'source sha rows pairs first last conflicts multi').to_string(index=False))
 assert sum(r[3] for r in rows)==4084
 d.drop(columns=['text']).to_parquet(P/'routes.parquet',index=False)
 d.groupby(['kept','status','model','gen_served_model','gen_route'],dropna=False).size().to_csv(O/'routes.csv')
 print(d.groupby(['kept','status']).size(),d.loc[keep&d.model.isin(focus)].groupby(['model','status']).size())
 t['status']=[status(a,b,False) for a,b in zip(t.model,t.returned_model)]
 t.loc[t.evidence_tier.isin(['unverified_gateway','dated_qwen']),'status']='risk'
 t.drop(columns=['text','prompt','system_prompt']).to_parquet(P/'external-provenance.parquet',index=False)
 t.groupby('status model access_provider requested_model returned_model evidence_tier'.split()).size().to_csv(O/'external-snapshots.csv')
 checks=[]
 for v,p in [('v15',OLD/'data/15/ntl_open_pool.parquet'),('v23',src),('filtered',D/'v23.parquet'),('latest',P/'assets/name-that-llm-open-pool/ntl_open_pool.parquet')]:
    if not p.exists():continue
    x=pd.read_parquet(p,columns=['flag_gemini37_routing_risk','source_dataset'])
    checks.append([v,len(x),x.source_dataset.nunique(),x.flag_gemini37_routing_risk.sum(),sha(p)])
 print(save('risk',checks,'snapshot n sources flags sha'))
 print(d.loc[d.status=='contradiction',['model','gen_served_model']].value_counts().head())
if __name__=='__main__':run()
