"""Stream public reader blocks on Apple silicon. Check against original A100 scores."""
from bc_core13 import *
from safetensors import safe_open
from transformers import AutoConfig,AutoModel
from accelerate import init_empty_weights
from common13 import P,sha,pd
import sys,shutil
d=P/'bc'
def settings(tag):
    base=d/(tag+'-base');cfg=AutoConfig.from_pretrained(base,local_files_only=True)
    cfg._attn_implementation='sdpa'
    with init_empty_weights():
        model=AutoModel.from_config(cfg,attn_implementation='sdpa',trust_remote_code=False).eval()
    index=json.load(open(base/'model.safetensors.index.json'))['weight_map']
    model.rotary_emb.to('mps')
    return model,index
def put(model,tag,index,names):
    groups={}
    for n in names:
        path='model.'+n if 'model.'+n in index else n
        groups.setdefault(index[path],[]).append((n,path))
    for fn,pairs in sorted(groups.items()):
        with safe_open(d/(tag+'-base')/fn,framework='pt',device='cpu') as s:
            for n,path in pairs:
                part,key=n.rsplit('.',1);mod=model.get_submodule(part)
                w=s.get_tensor(path).to(device='mps',dtype=torch.float16)
                assert w.shape==getattr(mod,key).shape
                setattr(mod,key,torch.nn.Parameter(w,requires_grad=False))
def infer(tag,data,lens,g,folder,where):
    raw=json.load(open(d/tag/'meta.json'));cfg=raw['cfg']
    packs=packs13(g,lens,cfg);adapter=load_file(d/tag/'adapter_model.safetensors')
    model,index=settings(tag);ns=list(dict(model.named_parameters()))
    assert len(model.layers)==40
    bank=torch.full((len(data),len(cfg['layers']),2,5120),float('nan'))
    put(model,tag,index,[x for x in ns if not x.startswith('layers.')])
    t0=time.time();n=0
    for left in range(0,40,8):
        right=left+8;status=folder/f'block-{right}.pt'
        if status.exists():
            bank=torch.load(status,map_location='cpu',weights_only=True)
            n+=8*(7 if tag=='q14' else 4)
            continue
        put(model,tag,index,[x for x in ns if x.startswith('layers.') and left<=int(x.split('.')[1])<right])
        layers=list(model.layers)[left:right]
        for j,layer in enumerate(layers,left):
            nc=merge13(layer,j,adapter,cfg['alpha']/cfg['r']);assert nc==(7 if tag=='q14' else 4);n+=nc
        for i,batch in enumerate(packs):
            ids,pos,mask,spans=encode13(batch,data,lens,cfg,'mps')
            f=folder/f'{left}-{i}.npy'
            if left==0:z=model.embed_tokens(ids)
            else:z=torch.tensor(np.load(f),device='mps')
            z=forward13(model,z,pos,mask,layers,left,cfg,spans,bank)
            if right<40:
                arr=z.cpu().numpy()
                assert np.isfinite(arr).all();np.save(folder/f'{right}-{i}.npy',arr)
            if i%300==0:print(tag,'block',right,'pack',i,len(packs),'elapsed',round(time.time()-t0,1))
        assert torch.isfinite(bank[:,:sum(k<=right for k in cfg['layers'])]).all()
        tmp=folder/'bank.tmp';torch.save(bank,tmp);tmp.replace(status)
        for layer in layers:layer.to('meta')
        if left:
            for i in range(len(packs)):(folder/f'{left}-{i}.npy').unlink(missing_ok=True)
        gc.collect();torch.mps.empty_cache()
    assert n==len(adapter)//2
    heads=load_file(d/tag/'heads.safetensors')
    pred=classify13(cfg,heads,bank,packs)
    tmp=where.with_suffix('.tmp.npz');np.savez_compressed(tmp,**pred,merged=n,seconds=time.time()-t0);tmp.replace(where)
    # This directory contains only reproducible intermediate activations for the completed chunk.
    for f in folder.glob('block-*.pt'):f.unlink()
    return pred
def check(tag,z,ix):
    orig=np.load(d/'g10-bc-out.npz')
    for key in ['plain','center']:
        a=orig[tag+'_'+key][ix];b=z[key];delta=abs(a-b)
        print('A100 comparison',tag,key,len(ix),float(np.mean(delta)),float(np.max(delta)),np.mean(a.argmax(1)==b.argmax(1)))
        assert np.isfinite(b).all() and np.mean(delta)<.05 and np.mean(a.argmax(1)==b.argmax(1))>.94
    assert np.array_equal(orig[tag+'_multi'][ix],z['multi'])
def chunks(g):
    groups={}
    for j,id in enumerate(g):groups.setdefault(id,[]).append(j)
    acc=[]
    for vals in groups.values():
        if len(acc)+len(vals)>2600:
            yield np.sort(acc);acc=[]
        acc.extend(vals)
    if acc:yield np.sort(acc)
@torch.inference_mode()
def work(tag):
    assert tag in ['q14','phi']
    raw=json.load(open(d/tag/'meta.json'))
    for rec in pd.read_csv('results/bc-assets.csv').itertuples():
        if rec.file.startswith((tag+'/',tag+'-base/')):assert sha(d/rec.file)==rec.sha
    spec=d/'g10-counter.npz';ident=hashlib.sha256((sha(spec)+sha(Path(__file__))+sha(Path('bc_core13.py'))).encode()).hexdigest()
    folder=d/(tag+'-mac-'+ident[:10]);folder.mkdir(exist_ok=True)
    old=np.load(d/'g10-bc-in.npz');g0=old['g']
    ix=np.flatnonzero(np.isin(g0,np.unique(g0)[:55]))
    inp=dict(np.load(spec));g=inp['g'];n=len(g)
    arrays={'plain':np.full((n,18),np.nan,dtype='f4'),'center':np.full((n,18),np.nan,dtype='f4'),'multi':np.zeros(n,bool)}
    seconds=0.
    for i,idx in enumerate([ix,*chunks(g)]):
        dest=folder/f'part-{i}.npz'
        if not dest.exists():
            src=inp if i else old
            act=folder/f'temp-{i}';act.mkdir(exist_ok=True)
            print('run group',tag,i,len(idx),time.ctime())
            infer(tag,src[tag][idx],src[tag+'len'][idx],src['g'][idx],act,dest)
            gc.collect();torch.mps.empty_cache()
        chk=dict(np.load(dest))
        if not i:check(tag,chk,idx);continue
        for k in arrays:arrays[k][idx]=chk[k]
        seconds+=float(chk['seconds'])
    assert all(np.isfinite(a).all() for a in arrays.values())
    dest=d/(tag+'-counter.npz');tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays,digest=sha(spec),merged=chk['merged'],seconds=seconds,labels=raw['labels']);tmp.replace(dest)
if __name__=='__main__':work(sys.argv[1])
