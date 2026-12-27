"""Layer-18 input cache. No prompt or label is encoded in the inputs."""
import numpy as np,torch,time,hashlib,os
from tokenizers import Tokenizer
from transformers import AutoModel
from reader_features13 import partition
from panels import ds,P,D,sha,Path
root=P/'lora13'
def atomic(name,**kw):
    tmp=name.with_suffix('.tmp.npz');np.savez(tmp,**kw);os.replace(tmp,name)
def train_groups():
    ds.init()
    f=np.load(P/'reader.npz')
    assert np.array_equal(ds.ids,f['ids'])
    g=f['group'];seq=f['seq'];train=f['train']
    groups=[(j,) for j in range(len(ds.txt))]
    for a in np.split(train,np.flatnonzero(np.diff(g[train]))+1):
        groups.append(tuple(seq[a]))
    keys=[hashlib.sha256(t.encode()).digest() for t in ds.txt]
    rng=np.random.default_rng(11339)
    for fold in range(5):
        j=rng.permutation(np.flatnonzero(ds.fold==fold))
        for u in range(0,len(j),4):groups+=partition(j[u:u+4],keys)
    assert (np.bincount(np.concatenate(groups))==4).all()
    assert all(len(set(ds.fold[list(a)]))==1 for a in groups)
    return groups,ds.txt
def tokens(text):
    tt=Tokenizer.from_file(str(D/'Qwen3-4B-Base/tokenizer.json'))
    return [v.ids[:192] for v in tt.encode_batch(list(text),add_special_tokens=False)]
def load_model():
    model=AutoModel.from_pretrained(D/'Qwen3-4B-Base',dtype=torch.float16,local_files_only=True,attn_implementation='sdpa')
    model.eval().requires_grad_(False)
    return model
def stem():
    model=load_model()
    model.layers=model.layers[:18];model.config.num_hidden_layers=18
    model.norm=torch.nn.Identity()
    return model.to('mps')
def prepare(groups,tok):
    x=[];meta=[]
    for b,group in enumerate(groups):
        item=[]
        for i in group:
            s=len(item)+1;item.extend([151643,*tok[i],151645])
            meta.append([b,i,s,len(item)-1])
        x.append(item)
    lengths=np.array(list(map(len,x)));n=int(lengths.max())
    assert n<=776
    return np.asarray([t+[151643]*(n-len(t)) for t in x]),lengths,np.array(meta)
def attend(lens,n,dev='mps'):
    v=torch.arange(n,device=dev)[None,:]<torch.as_tensor(lens,device=dev)[:,None]
    return v[:,None,None,:].expand(len(lens),1,n,n).contiguous()
@torch.no_grad()
def run_stem(model,ids,lens):
    t=torch.as_tensor(ids,device='mps')
    return model(input_ids=t,attention_mask=attend(lens,t.size(1)),use_cache=False).last_hidden_state
def encode(groups,text,folder):
    folder.mkdir(exist_ok=True,parents=True)
    tok=tokens(text);model=None
    sizes=np.asarray([sum(len(tok[i])+2 for i in group) for group in groups])
    order=np.argsort(-sizes,kind='stable');idx=0;out=[];tick=time.time()
    ident=hashlib.sha256((sha(Path(__file__))+sha(D/'q4.json')+str(groups)+str(tok)).encode()).hexdigest()
    check=folder/'key.txt'
    if not check.exists():check.write_text(ident)
    assert check.read_text()==ident
    while idx<len(order):
        sel=order[idx:idx+max(1,1024//sizes[order[idx]])];target=folder/f'{idx}.npz'
        ids,lens,meta=prepare([groups[i] for i in sel],tok)
        if not target.exists():
            if model is None:model=stem()
            x=run_stem(model,ids,lens).cpu().numpy()
            assert np.isfinite(x).all()
            atomic(target,x=x,meta=meta,lens=lens)
        out.extend((idx,b,len(groups[j]),sizes[j],j) for b,j in enumerate(sel))
        if idx==0 or len(out)//400>idx//400:print('stem',idx,len(order),round(time.time()-tick,2))
        idx+=len(sel)
    atomic(folder/'index.npz',index=np.asarray(out),digest=ident)
if __name__=='__main__':encode(*train_groups(),root/'train')
