"""Frozen joint representations, computed on-device. Cache keys use texts and weights only."""
from panels import *
from pathlib import Path
import hashlib,json,time
from tokenizers import Tokenizer
def partition(ix,keys):
    rows=sorted(ix,key=keys.__getitem__)
    stride=(len(rows)+3)//4
    return [tuple(rows[j::stride]) for j in range(stride)]
def build():
    keys=[hashlib.sha256(t.encode()).digest() for t in ds.txt]
    assert len(set(keys))==len(keys)
    singles=[(i,) for i in range(len(ds.txt))]
    train=[]
    rng=np.random.default_rng(20919)
    for trial in range(2):
        for j in np.unique(ds.groups):
            ids=rng.permutation(np.flatnonzero(ds.groups==j))
            for block in np.array_split(ids,5+trial):
                train.extend(partition(block,keys))
    store={k:0 for k in singles+train};panels={}
    for mode in MODES:
        for i in range(30):
            name=f'{mode}{i}'
            t=np.load(D/'kpanels'/f'{name}.npz');ix=t['ix'];g=t['group']
            part=[(j,) for j in ix[g<0]]
            for h in np.unique(g[g>=0]):
                docs=ix[g==h];assert np.unique(ds.fold[docs]).size==1
                part.extend(partition(docs,keys))
            store.update(dict.fromkeys(part));panels[name]=(ix,part)
    seq=[];gid=[]
    for i,key in enumerate(store):
        a=len(seq);seq.extend(key);gid.extend([i]*len(key))
        store[key]=np.arange(a,len(seq))
    out=dict(seq=seq,group=gid,train=np.concatenate([store[k] for k in train]),ids=ds.ids,fold=ds.fold)
    for name,(ix,part) in panels.items():
        loc={v:r for k in part for v,r in zip(k,store[k])}
        out[name]=np.asarray([loc[i] for i in ix])
        assert np.array_equal(np.asarray(seq)[out[name]],ix)
    return list(store),out
def compute(model,groups,tokens,dev):
    import torch
    import torch.nn.functional as F
    seq=[];spans=[]
    for i,group in enumerate(groups):
        item=[]
        for k in group:
            j=len(item);item+=[151643]+tokens[k]+[151645];spans.append((i,j+1,len(item)-1))
        seq.append(item)
    n=max(map(len,seq))
    ids=torch.tensor([x+[151643]*(n-len(x)) for x in seq],device=dev)
    valid=torch.arange(n,device=dev)[None,:]<torch.tensor(list(map(len,seq)),device=dev)[:,None]
    allow=valid[:,None,None,:].expand(len(seq),1,n,n).contiguous()
    with torch.inference_mode():
        z=model(input_ids=ids,attention_mask=allow,use_cache=False,output_hidden_states=True).hidden_states
        out=[]
        for j in (8,18,30):
            a=F.normalize(z[j].float(),dim=-1)
            out.append(torch.stack([a[i,s:e].mean(dim=0) for i,s,e in spans]))
        return torch.stack(out,dim=1).cpu().numpy().astype('f2')
def run():
    import torch
    from transformers import AutoModel
    ds.init();keys,m=build();base=D/'Qwen3-4B-Base'
    tokenizer=Tokenizer.from_file(str(base/'tokenizer.json'))
    tok=[v.ids[:192] for v in tokenizer.encode_batch(list(ds.txt),add_special_tokens=False)]
    assert min(map(len,tok))>0
    digest=hashlib.sha256((sha(Path(__file__))+sha(D/'q4.json')+sha(D/'assets/name-that-llm/train.csv')+str(keys)).encode()).hexdigest()
    dest=P/('reader-'+digest[:16]);dest.mkdir(exist_ok=True)
    size=np.array([sum(len(tok[j])+2 for j in k) for k in keys])
    idx=np.argsort(-size,kind='stable')
    nb=len(idx);off=np.r_[0,np.cumsum([len(k) for k in keys])]
    start=time.time();print('packs',nb,'docs',off[-1],'tokens',size.sum(),digest)
    model=None;X=np.empty((off[-1],3,2560),'f2')
    i=0;b=0
    while i<nb:
        batch=idx[i:i+max(1,1800//size[idx[i]])]
        path=dest/f'{i}.npy';rows=np.concatenate([np.arange(off[j],off[j+1]) for j in batch])
        if not path.exists():
            if model is None:
                model=AutoModel.from_pretrained(base,dtype=torch.float16,local_files_only=True,attn_implementation='sdpa').eval().to('mps')
                first=keys[idx[0]]
                a=compute(model,[first],tok,'mps')[0]
                z=compute(model,[first[:1]],tok,'mps')[0]
                duo=compute(model,[first,first[:1]],tok,'mps')
                diff=np.linalg.norm((a-z).astype(float));err=np.max(abs(duo[0]-a))
                print('test cross-reader change and isolation',diff,err,abs(duo[-1]-z).max())
                assert diff>.002 and err<.005 and abs(duo[-1]-z).max()<.005
            data=compute(model,[keys[j] for j in batch],tok,'mps')
            assert data.shape==(len(rows),3,2560) and np.isfinite(data).all()
            tmp=path.with_suffix('.tmp.npy');np.save(tmp,data);tmp.replace(path)
        X[rows]=np.load(path)
        i+=len(batch);b+=1
        if b%100==0 or b==1:print(i,nb,round(time.time()-start,2),flush=True)
    np.savez(P/'reader.tmp.npz',x=X,digest=digest,**m)
    (P/'reader.tmp.npz').replace(P/'reader.npz')
if __name__=='__main__':run()
