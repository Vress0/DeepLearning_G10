from pair12 import *
from experts12 import *
from live12 import frames
from readers11 import module
import time
def make():
 s.setup();external,_,z=frames()
 fn=module(next(OLD.glob('data/*-code/pbfeat.py')))
 col=pd.read_parquet(next(OLD.glob('data/*code/pb_train_int4_d9.parquet'))).set_index('id').loc[s.data.id]
 spec=json.load(open(P/'assets/ntl-prefixb-full-115/spec.json'));cols=spec['features_54']+spec['features_61']
 x=col[cols].values
 texts=pd.concat([s.data.set_index('id').text,external.text]);assert texts.index.is_unique
 folder=OLD/'paired-check-v1'
 g=np.load(folder/'GLM_real.npz');f=np.load(folder/'flash_real.npz')
 ix=pd.Index(f['ids']).get_indexer(g['ids'])
 rows=[];ids=[]
 for i,j in enumerate(ix):
    if j<0:continue
    a,b=g['token'][i],f['raw'][j];n=evidence11.span(a);assert n==evidence11.span(b)
    e=g['ids'][i];row=fn.features(b[:n,:4],a[:n,:4],len(texts[e]),512)
    rows.append([row[fn.NAMES.index(n)] for n in cols]);ids.append(e)
 xx=pd.DataFrame(rows,index=ids,columns=cols);idx=pd.Index(s.data.id).get_indexer(ids)
 assert (idx>=0).sum()==811 and np.isfinite(xx).all().all()
 pd.DataFrame({'feature':cols,'MAE_sd':np.abs(xx.values[idx>=0]-x[idx[idx>=0]]).mean(0)/x.std(0).clip(1e-6)}).to_csv(O/'pb_shift.csv',index=False)
 out=np.zeros((len(xx),18))
 for j,(t,v) in enumerate([*s.split,(np.arange(len(x)),[-1])]):
    path=P/f'live115-{j}.npz';use=np.isin(idx,v)
    if not path.exists():
        tick=time.time();ll=pbhead(x[t],s.y[t],xx.values[use]);print(j,use.sum(),time.time()-tick)
        np.savez(path,ll=ll,ids=xx.index[use].to_numpy(str))
    obj=np.load(path);assert (obj['ids']==xx.index[use]).all()
    out[use]=obj['ll']
 np.savez(P/'livepb.npz',ids=np.array(ids),labels=s.labels.astype(str),ll=out,x=xx.values)
def proxy():
 d=np.load(OLD/'likelihood.npz');native=np.load(P/'assets/ntl-e11b-audit-oofs/e11b_component_oofs_2699.npz')
 ix=pd.Index(native['ids']).get_indexer(s.data.id);assert ix.min()>=0
 assert np.array_equal(native['labels'][native['y'][ix]],s.data.model)
 u=pd.DataFrame(dict(g=s.groups,fold=native['folds'][ix]));assert u.groupby('g').fold.nunique().max()==1
 mat=native['native_q8_plain'][ix][:,[list(native['labels']).index(v) for v in s.labels]]
 q=np.load(OLD/'newpool.npz')['probs']
 model=softmax((.65*mat+.25*log(d['27Bproxy'])+.30*log(q))/1.35,1)
 return {**{n:d[n] for n in ['calD','six','27Bproxy']},'e11':model,'native':softmax(mat,1)}
def evaluate():
 s.setup();z=np.load(P/'livepb.npz');hd=np.load(OLD/'live_pair_oof.npz')
 live=pd.DataFrame(z['ll'],index=z['ids'],columns=z['labels'])
 ll=live.reindex(s.data.id).values;outputs={};summary=[]
 for name,p in proxy().items():
    q=fusion.queue(p,s.labels);ok=q[np.isfinite(ll[q]).all(1)]
    base=fusion.specialist(p,s.labels,q,hd['z'][q])
    for method,values in [('A',(.55,1.2)),('E',(.6,.72))]:
        cand=hybrid(p,s.labels,ok,ll[ok],*values)
        cand[np.isnan(ll[:,0])]=base[np.isnan(ll[:,0])]
        outputs[name+method]=cand
        summary.append([name,method,len(q),len(ok),*measure(base,cand,s.y,s.groups)])
    outputs[name]=base
 ext,_,ex=frames();p=ex['base'];cur=ex['post']
 x=live.reindex(index=ex['ids'],columns=ex['labels']).values
 valid=np.flatnonzero(np.isfinite(x).all(1)&np.isin(np.arange(len(ext)),ex['scored'] if ex['scored'].dtype!=bool else np.flatnonzero(ex['scored'])))
 print('external',ex['scored'].shape,len(valid));assert len(valid)==182
 for method,values in [('A',(.55,1.2)),('E',(.6,.72))]:
    q=hybrid(p,ex['labels'],valid,x[valid],*values)
    after=fusion.blend_batch(q,ex['clusters'])
    summary.append(['external',method,len(valid),len(valid),*measure(ex['final'],after,ex['y'],ex['groups'])])
    outputs['external'+method]=after
 np.savez(P/'hybrids.npz',ids=s.data.id.to_numpy(str),labels=s.labels.astype(str),**outputs)
 table=pd.DataFrame(summary,columns='model hypothesis eligible ready base BA pp lo hi fixed hurt'.split())
 table.to_csv(O/'livepb.csv',index=False);print(table.round(4).to_string(index=False))
if __name__=='__main__':
 if not (P/'livepb.npz').exists():make()
 evaluate()
