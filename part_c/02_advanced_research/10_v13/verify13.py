from common13 import *
import tempfile,unittest,sys
from unittest.mock import patch
from v13_compare import compare
def env(joint=False):
 e={'__name__':'audit_pkg'}
 for c in cells('package-flash-syntax/v13.ipynb' if joint else 'package-flash-context/v13.ipynb')[:-1]:
    exec(compile(c,'audit','exec'),e)
 return e
def check_local(joint=False):
 e=env(joint)
 import torch,inspect
 assert e['F'] is torch.nn.functional and inspect.unwrap(e['score']).__globals__['F'].linear is torch.nn.functional.linear
 assert e['FLASH_LABELS_13']==['gemini-3.7-flash','gemini-3.8-flash']
 d=np.load(P/'depth.npz');z=np.load(P/'depth-fit.npz')
 a,k,t,y,m=external();ix=pd.Index(d['ids']).get_indexer(t.index)
 x=d['x'][ix,::2].reshape(len(ix),-1)
 assert ix.min()>=0
 v=e['axis_score'](x);assert np.allclose(v,z['pairlevels'][ix],atol=1e-5)
 l=k['labels'];p=k['post'];g=k['clusters'];txt=t.text.to_numpy()
 expected=np.load(P/'union-compare.npz')['scaleconfirmedfinal']
 if joint:
    expected=np.load(P/'synergy-compare.npz')['scaleaugmentedfinal']
    with np.load(P/'flash-syntax.npz') as head:
        idx=pd.Index(head['external_ids']).get_indexer(t.index)
        assert np.allclose(e['syntax13'](txt),head['external'][idx])
 prior=k['after'];use=e['prepare_rows'](p,g,l)
 e['clear']=lambda:None
 def replay(cmd,**kwargs):np.savez(cmd[-1],features=x[use],peak=0,elapsed=0)
 with tempfile.TemporaryDirectory() as tmp:
    args=(p,g,l,txt,Path(tmp),Path(tmp));meta={}
    with patch('subprocess.run',replay):
        q=e['flash13'](*args,lambda:3500,meta)
    print('local',meta)
    assert meta['flash13']['state']=='applied'
    actual=e['blend_batch'](q,g,.15)
    assert np.allclose(actual,expected,atol=1e-6)
    assert np.array_equal(actual.argmax(1),expected.argmax(1))
    assert np.array_equal(e['flash13'](*args,lambda:1499,meta),p) and meta['flash13']['state']=='budget'
    print('replay BA',metrics(prior,actual,y,t.ancestry_group_id.values))
    with patch('subprocess.run',side_effect=TimeoutError()),patch('traceback.print_exc'):
        assert np.array_equal(e['flash13'](*args,lambda:3100,meta),p) and meta['flash13']['state']=='fallback'
    assert e['FLASH_WORKER'] and 'AutoModel' in e['FLASH_WORKER']
 return e
def check_remote(name,v=1):
 exact=name.startswith('exact-') or name=='context-exact'
 triple=name.startswith('triple-')
 guard=exact or triple or name.startswith('guard-') or name=='context-guard'
 folder=P/f'{name}-v{v}';pkg=(P if name not in ('flash-context','flash-syntax','context-guard','context-exact','triple-guard') else Path('.'))/('package-'+name)
 md,live=[json.load(open(d/'kernel-metadata.json')) for d in [pkg,folder]]
 assert cells(folder/live['code_file'])==cells(pkg/md['code_file'])
 for q in ['dataset_sources','competition_sources','model_sources','kernel_sources']:assert sorted(md[q])==sorted(live[q])
 assert md['id']==live['id'] and md['is_private'] and live['is_private'] and not live['enable_internet'] and not md['enable_internet']
 assert json.load(open(folder/'push.json'))['sha']==sha(pkg/'v13.ipynb') and json.load(open(folder/'status.json'))['status']=='COMPLETE'
 assert cells(pkg/md['code_file'])[:-1]==cells('package-context-exact/v13.ipynb' if exact else 'package-triple-guard/v13.ipynb' if triple else 'package-context-guard/v13.ipynb' if guard else 'package-flash-syntax/v13.ipynb' if name.endswith(('-syntax','-joint')) else 'package-flash-context/v13.ipynb')[:-1]
 name=name.removesuffix('-fixed').removesuffix('-joint')
 if exact:name=name.removeprefix('exact-')
 elif triple and name!='triple-guard':name=name.removeprefix('triple-')
 elif guard:name=name.removeprefix('guard-')
 def confirm_hardware(report):
    assert report['state']=='applied'
    for model,n in [('q14',280),('phi',160)]+([('mistral',280)] if triple else []):
        item=report['hardware'][model]
        assert item['pairs']==n and len(item['peak'])==2 and max(item['peak'])<15000 and min(item['peak'])>10000
        assert 0<item['seconds']<6600
 if guard and name=='smoke':
    confirm_hardware(json.load(open(folder/'stress.json'))['guard']);return
 if name in ('audit-smoke','smoke'):
    assert json.load(open(folder/'stress.json'))['flash13']['state']=='applied'
    return
 val=json.load(open(folder/'validation.json'));print(name,val['total'],val.get('guard' if guard else 'flash13'))
 assert val['total']<28800 and not any(k.endswith(('error','fallback')) for k in val)
 assert val['native'].get('members')==5 and all(val[model]['count']==val['count'] for model in ['N','Q','native'])
 sub=pd.read_parquet(folder/'submission.parquet');labels=old('k-scale-v1/kcheck')['labels']
 assert sub.id.is_unique and not sub.isna().any().any() and sub.model.isin(labels).all() and list(sub)==['id','model'] and len(sub)==val['count']
 if name in ('flash-context','flash-syntax','context-guard','context-exact','triple-guard'):
    sample=pd.read_parquet(V.resolve().parents[1]/'name-that-llm/sample_submission.parquet')
    assert sub.id.tolist()==sample.id.tolist() and sub.dtypes.equals(sample.dtypes)
    assert val['guard' if guard else 'flash13']['state'] in ('empty','applied')
    return
 assert val['contrast']['status']=='applied' and val['aligned']>0
 if guard:confirm_hardware(val['guard'])
 else:assert val['flash13']['state']=='applied' and val['flash13']['peak']<14900
 r=np.load(folder/'replay.npz')
 assert np.array_equal(labels,r['labels'])
 assert np.array_equal(sub.id,pd.Series(r['ids']).sample(frac=1,random_state=401))
 assert np.array_equal(sub.set_index('id').loc[r['ids']].model,labels[r['after'].argmax(1)])
 for pre,post in [('base','before'),('adjusted','after')]:
    assert np.allclose(fusion.blend_batch(r[pre],r['g']),r[post])
    assert np.allclose(r[post].sum(1),1) and np.isfinite(r[post]).all()
 if name=='scale':
    a,k,t,y,m=external();assert np.array_equal(k['ids'],r['ids'])
    print('baseline same decisions',np.mean(k['after'].argmax(1)==r['before'].argmax(1)))
    m['other_articles']=~m['development']
 else:
    order=pd.read_csv(P/'confirm_ids.csv').set_index('id')
    t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[order.index]
    assert np.array_equal(np.random.default_rng(8443).permutation([f'unlabeled-{i:04d}' for i in range(len(t))]),r['ids'])
    y=t.model.map(list(labels).index).values
    m=dict(all=np.ones(len(y),bool),new_topics=order.fresh.values,known_topics=~order.fresh.values,traceable=~t.evidence_tier.isin(['dated_qwen','unverified_gateway']).values)
 if guard:
    protected=[list(labels).index(v) for v in ['glm-5.3','glm-5.3-flash','kimi-k3']]
    assert np.array_equal(r['base'][:,protected],r['adjusted'][:,protected])
    assert np.array_equal(r['base'][r['g']<0],r['adjusted'][r['g']<0])
    name=('triple-' if triple else 'guard-')+name
 tbl=[];rec=[]
 for stage,x,z in [('pre','base','adjusted'),('final','before','after')]:
    for group,mask in m.items():
        tbl.append([stage,group,*metrics(r[x][mask],r[z][mask],y[mask],t.ancestry_group_id.values[mask])])
    for j,lab in enumerate(labels):
        sel=y==j;ca=r[x][sel].argmax(1)==j;cb=r[z][sel].argmax(1)==j
        rec.append([stage,lab,sel.sum(),ca.sum(),cb.sum(),sum(~ca&cb),sum(ca&~cb),(cb.mean()-ca.mean())*100/18])
 save(name+'-classes',rec,'stage label n TP0 TP1 fixed hurt net_pp')
 print(save(name,tbl,'stage group '+met).query("stage=='final'").round(6).to_string(index=False))
if __name__=='__main__':
 if len(sys.argv)==1:check_local();check_local(True)
 else:check_remote(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1)
