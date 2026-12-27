"""Causal prefix reader on Apple silicon. Use public adapters at a fixed revision, not notebook code."""
from counter_mac13 import settings,put,d
from mistral_mac13 import data,Tokenizer
from common13 import P,pd,np,sha
from safetensors.torch import load_file
import os,torch,sys,gc,json,time,hashlib,re
root=P/'partner'
def inputs(split):
    texts,g=data(split);tok=Tokenizer.from_file(str(d/'q14/tokenizer.json'));tok.no_padding();tok.no_truncation()
    tokens=[v.ids[:512] for v in tok.encode_batch(list(texts),add_special_tokens=False)]
    sep=tok.token_to_id('<|im_start|>');assert sep is not None and min(map(len,tokens))>0
    assert not any(sep in v for v in tokens)
    groups={}
    for i,j in enumerate(g):
        if j>=0:groups.setdefault(j,[]).append(i)
    partner=np.full(len(g),-1)
    seq=[];start=[]
    for i,j in enumerate(g):
        pe=next((k for k in groups.get(j,[]) if k!=i),-1)
        partner[i]=pe
        prefix=tokens[pe][:256]+[sep] if pe>=0 else []
        seq.append(prefix+tokens[i]);start.append(len(prefix))
    if split=='main':
        assert not set(g[:4000])&set(g[4000:])
        inactive=np.flatnonzero(partner<0)
        assert all(seq[j]==tokens[j] for j in inactive)
        paired=np.flatnonzero(partner>=0);seq+=[tokens[i] for i in paired];start+=[0]*len(paired)
    else:
        frame=pd.read_parquet(P/'reader-external.parquet')
        at=np.flatnonzero(partner>=0)
        assert np.all(frame.batch.values[at]==frame.batch.values[partner[at]])
    return seq,np.array(start),partner
def verify():
    w=pd.read_csv('results/partner-weights.csv');assert len(w)==11
    for row in w.itertuples():assert row.license=='Apache-2.0' and sha(root/row.file)==row.sha256
    desc=next(v for v in (root/'README.md').read_text().splitlines() if v.startswith('**Classes'))
    labels=np.array(re.findall(chr(96)+'([^'+chr(96)+']+)'+chr(96),desc))
    assert np.array_equal(labels,np.load(d/'labels.npz')['labels'])
    for i in range(5):
        cfg=json.load(open(root/f'fold{i}/adapter_config.json'))
        assert cfg['r']==64 and cfg['lora_alpha']==128 and cfg['base_model_name_or_path']=='Qwen/Qwen3-14B-Base'
    return labels
def adapt(layer,no,adapters):
    n=0
    for sd in adapters:
        for key,A in sd.items():
            if '.lora_A.' not in key or f'layers.{no}.' not in key:continue
            w=layer.get_submodule(key.split(f'layers.{no}.',1)[1].split('.lora_A.')[0]).weight
            B=sd[key.replace('.lora_A.','.lora_B.')]
            assert (B.shape[0],A.shape[1])==tuple(w.shape) and A.shape[0]==B.shape[1]==64
            w.add_(((B.to('mps',torch.float32)@A.to('mps',torch.float32))*.4).to(w.dtype));n+=1
    assert n==35
def batches(lengths,cap):
    rows=[]
    for j in sorted(range(len(lengths)),key=lambda i:-lengths[i]):
        if rows and (len(rows)+1)*lengths[rows[0]]>cap:yield rows;rows=[]
        rows.append(j)
    if rows:yield rows
@torch.inference_mode()
def infer(seqs,starts,adapters,where,cap=1792):
    where.mkdir(exist_ok=True,parents=True);lengths=list(map(len,seqs))
    packs=list(batches(lengths,cap));t0=time.time()
    fingerprint=hashlib.sha256(json.dumps([seqs,starts.tolist(),cap]).encode()).hexdigest()
    save=where/'result.npz'
    if save.exists():
        f=np.load(save);assert str(f['fingerprint'])==fingerprint
        return f['p']
    model,index=settings('q14');names=list(dict(model.named_parameters()))
    put(model,'q14',index,[n for n in names if not n.startswith('layers.')])
    head=sum(sd['base_model.model.score.weight'].float()*.2 for sd in adapters).to('mps',torch.float16)
    assert head.shape==(18,5120)
    p=np.full((len(seqs),18),np.nan)
    for left in range(0,28,7):
        right=left+7;marker=where/f'{right}.complete'
        if marker.exists():
            assert marker.read_text()==fingerprint
            continue
        put(model,'q14',index,[n for n in names if n.startswith('layers.') and left<=int(n.split('.')[1])<right])
        layers=list(model.layers)[left:right]
        for no,layer in enumerate(layers,left):adapt(layer,no,adapters)
        for k,ix in enumerate(packs):
            width=lengths[ix[0]]
            if left:
                z=torch.tensor(np.load(where/f'{left}-{k}.npy'),device='mps')
            else:
                ids=torch.tensor([seqs[i]+[0]*(width-lengths[i]) for i in ix],device='mps')
                z=model.embed_tokens(ids)
            # Right padding is always in the future of every unpadded query.
            pos=torch.arange(width,device='mps')[None,:]
            rotation=model.rotary_emb(z,pos)
            block=torch.ones(width,width,dtype=torch.bool,device='mps').tril()[None,None]
            for layer in layers:
                z=layer(z,attention_mask=block,position_ids=pos,position_embeddings=rotation,use_cache=False)
                if isinstance(z,tuple):z=z[0]
            if right<28:
                tmp=where/f'{right}-{k}.tmp.npy';a=z.cpu().numpy()
                assert np.isfinite(a).all();np.save(tmp,a);tmp.replace(where/f'{right}-{k}.npy')
            else:
                hidden=model.norm(z).float()
                pool=torch.stack([hidden[j,starts[i]:lengths[i]].mean(0) for j,i in enumerate(ix)])
                p[ix]=torch.softmax((pool.half()@head.T).float(),1).cpu().numpy()
        for layer in layers:layer.to('meta')
        gc.collect();torch.mps.empty_cache()
        if right<28:
            tmp=where/'pending';tmp.write_text(fingerprint);tmp.replace(marker)
        if left and right<28:
            for k in range(len(packs)):(where/f'{left}-{k}.npy').unlink(missing_ok=True)
        print(where,right,len(seqs),sum(lengths),round(time.time()-t0,1),time.ctime(),flush=True)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    tmp=where/'result.tmp.npz';np.savez_compressed(tmp,p=p,fingerprint=fingerprint);tmp.replace(save)
    for f in where.glob('*.npy'):f.unlink()
    for f in where.glob('*.complete'):f.unlink()
    return p
def run(split):
    labels=verify();seq,starts,partner=inputs('main' if split=='test' else split)
    adapters=[load_file(root/f'fold{i}/adapter_model.safetensors') for i in range(5)]
    assert all(len(z)==393 for z in adapters)
    if split=='test':
        ix=np.r_[np.flatnonzero(starts>0)[:5],np.flatnonzero(starts==0)[:4]]
        x=[seq[i] for i in ix];y=starts[ix]
        a=infer(x,y,adapters,root/'test');b=infer(x[::-1],y[::-1],adapters,root/'single',cap=1)[::-1]
        print('padding max deviation',np.max(abs(a-b)),np.mean(a.argmax(1)==b.argmax(1)))
        assert np.array_equal(a.argmax(1),b.argmax(1)) and abs(a-b).max()<.015
        return
    assert (root/'test/result.npz').exists() and (root/'single/result.npz').exists()
    out=np.empty((len(seq),18))
    for j,i in enumerate(range(0,len(seq),1152)):
        sl=slice(i,i+1152);out[sl]=infer(seq[sl],starts[sl],adapters,root/split/str(j))
    solo=out[:len(partner)].copy()
    if split=='main':solo[partner>=0]=out[len(partner):]
    tmp=root/f'{split}.tmp.npz';np.savez_compressed(tmp,labels=labels,partner=partner,p=out[:len(partner)],solo=solo if split=='main' else np.array([]));tmp.replace(root/f'{split}.npz')
if __name__=='__main__':run(sys.argv[1])
