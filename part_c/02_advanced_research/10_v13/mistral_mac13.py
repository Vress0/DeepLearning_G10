"""Replay a public nested NF4 checkpoint on Apple silicon in small groups of layers."""
from bc_core13 import *
from common13 import sha, P,pd,OLD
from safetensors import safe_open
from accelerate import init_empty_weights
from transformers import AutoConfig,AutoModel
from tokenizers import Tokenizer
from counter_mac13 import chunks
import sys
root=P/'mistral'
def verify():
    items=json.load(open(root/'assets.json'))
    assert len(items)==12
    for rec in items:
        path=Path(rec['file']);assert path.stat().st_size==rec['size'] and sha(path)==rec['sha']
def nf4(file,key):
    get=lambda suffix:file.get_tensor(key+suffix)
    w=get('')
    if w.dtype!=torch.uint8:return w.half()
    state=json.loads(bytes(get('.quant_state.bitsandbytes__nf4').tolist()))
    assert state['quant_type']=='nf4' and state['blocksize']==64 and state['nested_blocksize']==256
    q=w.numpy().reshape(-1,32);codes=get('.quant_map').float().numpy();scale=get('.absmax').numpy().ravel()
    scales=get('.nested_quant_map').float().numpy()[scale]
    high=get('.nested_absmax').float().numpy()
    assert scales.size==q.shape[0] and scales.size%256==0
    scales.reshape(-1,256)[:]*=high[:,None]
    scales+=np.float32(state['nested_offset'])
    assert np.isfinite(scales).all() and (scales>=0).all()
    out=np.empty((len(q),64),np.float16)
    for a in range(0,len(q),65536):
        i=slice(a,a+65536)
        out[i,::2]=codes[q[i]>>4]*scales[i,None]
        out[i,1::2]=codes[q[i]&15]*scales[i,None]
    return torch.from_numpy(out.reshape(state['shape']))
def put(m,index,names):
    by={}
    for name in names:by.setdefault(index[name],[]).append(name)
    for fn,keys in by.items():
        with safe_open(root/'base'/fn,framework='pt',device='cpu') as f:
            for name in keys:
                part,k=name.rsplit('.',1);mod=m.get_submodule(part)
                w=nf4(f,name);assert w.shape==getattr(mod,k).shape
                setattr(mod,k,torch.nn.Parameter(w.to('mps'),requires_grad=False))
def setup():
    cfg=AutoConfig.from_pretrained(root/'base',local_files_only=True,trust_remote_code=False)
    assert cfg.model_type=='mistral' and cfg.hidden_size==5120 and cfg.num_hidden_layers==40
    cfg._attn_implementation='sdpa'
    with init_empty_weights():
        m=AutoModel.from_config(cfg,attn_implementation='sdpa',trust_remote_code=False).eval()
    m.rotary_emb.to('mps')
    return m,json.load(open(root/'base/model.safetensors.index.json'))['weight_map']
@torch.inference_mode()
def infer(seq,sizes,g,folder,where):
    folder.mkdir(exist_ok=True,parents=True)
    cfg=json.load(open(root/'head/meta.json'))['cfg']
    cfgs=load_file(root/'head/adapter_model.safetensors')
    assert cfg['is_bidirectional'] and cfg['cluster_cross_attn'] and len(cfgs)==560
    batches=packs13(g,sizes,cfg)
    model,index=setup();ns=list(dict(model.named_parameters()))
    put(model,index,[x for x in ns if not x.startswith('layers.')])
    bank=torch.full((len(seq),len(cfg['layers']),2,5120),float('nan'))
    t=time.time();n=0
    for a in range(0,40,5):
        b=a+5;file=folder/f'bank-{b}.pt'
        if file.exists():
            bank=torch.load(file,map_location='cpu',weights_only=True);n+=35;continue
        put(model,index,[x for x in ns if x.startswith('layers.') and a<=int(x.split('.')[1])<b])
        layers=list(model.layers)[a:b]
        for j,layer in enumerate(layers,a):
            u=merge13(layer,j,cfgs,cfg['alpha']/cfg['r']);assert u==7;n+=u
        for i,batch in enumerate(batches):
            ids,pos,mask,spans=encode13(batch,seq,sizes,cfg,'mps')
            z=model.embed_tokens(ids) if not a else torch.tensor(np.load(folder/f'{a}-{i}.npy'),device='mps')
            z=forward13(model,z,pos,mask,layers,a,cfg,spans,bank)
            if b<40:
                x=z.cpu().numpy();assert np.isfinite(x).all()
                np.save(folder/f'{b}-{i}.npy',x)
        assert torch.isfinite(bank[:,:sum(k<=b for k in cfg['layers'])]).all()
        tmp=folder/'bank.tmp';torch.save(bank,tmp);tmp.replace(file)
        for layer in layers:layer.to('meta')
        for i in range(len(batches)):(folder/f'{a}-{i}.npy').unlink(missing_ok=True)
        gc.collect();torch.mps.empty_cache()
        print(folder.name,b,len(batches),round(time.time()-t,2))
    assert n==280
    scores=classify13(cfg,load_file(root/'head/heads.safetensors'),bank,batches)
    assert all(np.isfinite(x).all() for x in scores.values())
    tmp=where.with_suffix('.tmp.npz');np.savez_compressed(tmp,**scores,merged=n,seconds=time.time()-t);tmp.replace(where)
    for f in folder.glob('bank-*.pt'):f.unlink()
def data(subset):
    if subset in ['main','small']:
        r=np.load(P/'bc/labels.npz')
        frame=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[r['ids']]
        texts=frame.text.values;g=r['group']
        if subset=='small':
            sel=np.isin(g,np.unique(g)[:9]);return texts[sel],g[sel]
        return texts,g
    assert subset=='transfer'
    f=pd.read_parquet(P/'reader-external.parquet');g=np.load(P/'bc/countermap.npz')['group'][-len(f):]
    assert len(g)==22746 and len(set(g))>1000
    return f.text.values,g
def main(subset):
    verify();texts,g=data(subset);meta=json.load(open(root/'head/meta.json'))
    cfg=meta['cfg']
    tt=Tokenizer.from_file(str(root/'base/tokenizer.json'));tt.no_padding();tt.no_truncation()
    seq=[z.ids[:cfg['max_pass_len']] for z in tt.encode_batch(list(texts),add_special_tokens=False)]
    sizes=np.array(list(map(len,seq)));assert sizes.min()>0 and sizes.max()<=320
    buf=np.zeros((len(seq),max(sizes)),'i')
    for i,v in enumerate(seq):buf[i,:len(v)]=v
    sig=hashlib.sha256((sha(Path(__file__))+sha(Path('bc_core13.py'))+sha(root/'assets.json')).encode()+g.tobytes()+buf.tobytes()+sizes.tobytes()).hexdigest()
    loc=root/(subset+'-'+sig[:14]);loc.mkdir(exist_ok=True)
    a={k:np.full((len(seq),18),np.nan,'f4') for k in ['plain','center']};a['multi']=np.zeros(len(seq),bool)
    hit=np.zeros(len(seq),int)
    for j,ix in enumerate(chunks(g)):
        f=loc/f'part-{j}.npz'
        if not f.exists():
            print(subset,j,len(ix),time.ctime())
            infer(buf[ix],sizes[ix],g[ix],loc/str(j),f)
            gc.collect();torch.mps.empty_cache()
        r=np.load(f);assert int(r['merged'])==280
        for k in a:a[k][ix]=r[k]
        hit[ix]+=1
    assert np.all(hit==1) and all(np.isfinite(v).all() for v in a.values())
    tmp=root/(subset+'.tmp.npz')
    np.savez_compressed(tmp,**a,labels=meta['labels'],digest=sig,group=g);tmp.replace(root/(subset+'.npz'))
if __name__=='__main__':main(sys.argv[1])
