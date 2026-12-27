"""Frozen 4B causal residual streams. No labelled features. Only held data + public matched sources."""
from flashplus import *
import time
def load_docs():
 x,e=data()
 ext=e.set_index('id')
 _,_,df,_,_=external()
 indices=df.index.union(pd.Index(old('external11')['ids']),sort=False)
 text=list(ds.txt)+ext.text.loc[indices].tolist();ids=list(ds.ids)+list(indices);panels=[]
 sources=[x[x.src.eq(src)&x.model.isin(F)].pivot_table(index='prompt_group',columns='model',values='text',aggfunc='first')[F].dropna() for src in ['c0nn1e','alperen5252525']]+[extra()]
 def stamps(t):
    t=t.casefold();return {key(t)[:150],*(t[i:i+90] for i in range(0,len(t)-89,30))}
 ban=set().union(*(stamps(t) for t in list(ds.txt)+list(e.text)))
 for j,s0 in enumerate(sources):
    s=s0.loc[~s0.map(lambda t:bool(stamps(t)&ban)).any(axis=1)]
    ban.update(set().union(*(stamps(t) for t in s.values.ravel())))
    idx=np.arange(s.size).reshape(-1,2)+len(text)
    panels.extend([j,i,v] for i,v in idx)
    text+=list(s.values.ravel());ids+=[f'pair{j}-{i:05}' for i in range(s.size)]
 assert len(set(ids))==len(text)
 return np.asarray(ids,str),text,np.array(panels)
def hidden(model,seq,device):
    import torch
    pad=151643;length=max(map(len,seq))
    tokens=torch.tensor([[pad]+s+[pad]*(length-len(s)) for s in seq],device=device)
    with torch.inference_mode():
        # Padding is at the right. Attention is strictly causal.
        z=model(input_ids=tokens,use_cache=False,output_hidden_states=True).hidden_states
        index=torch.arange(length,device=device)[None,:]
        size=torch.tensor(list(map(len,seq)),device=device)[:,None]
        mask=(index<size).float()
        out=[]
        for j in [8,18,30]:
            a=z[j][:,1:].float();a=torch.nn.functional.normalize(a,dim=-1)
            m=(a*mask[:,:,None]).sum(1)/size.float()
            r=(a*(mask*(2*index.float()/(size.float()-1).clamp(min=1)-1))[:,:,None]).sum(1)/size.float()
            out.extend([m,r])
        return torch.stack(out,1).cpu().numpy().astype('f2')
def run():
 from transformers import AutoModel
 from tokenizers import Tokenizer
 import torch
 ids,text,pairs=load_docs();base=D/'Qwen3-4B-Base'
 digest=h(h(''.join(text))+sha(Path(__file__))+sha(D/'q4.json'));folder=P/('depth-'+digest[:14]);folder.mkdir(exist_ok=True)
 tok=Tokenizer.from_file(str(base/'tokenizer.json'));seq=[v.ids[:192] for v in tok.encode_batch(text,add_special_tokens=False)]
 assert min(map(len,seq))>0;ix=np.argsort(list(map(len,seq)),kind='stable')
 print('frozen',digest,len(ids),len(pairs),flush=True)
 start=time.time();model=None
 tensor=np.empty((len(ids),6,2560),dtype='f2')
 for lo in range(0,len(ix),12):
    i=ix[lo:lo+12];file=folder/f'{lo}.npy'
    if not file.exists():
        if model is None:model=AutoModel.from_pretrained(base,dtype=torch.float16,local_files_only=True,attn_implementation='sdpa').eval().to('mps')
        result=hidden(model,[seq[u] for u in i],'mps');assert np.isfinite(result).all()
        temp=file.with_suffix('.tmp.npy');np.save(temp,result);temp.replace(file)
    tensor[i]=np.load(file)
    if lo%600==0:print(lo,len(ids),time.time()-start,flush=True)
 np.savez(P/'depth.tmp.npz',ids=ids,x=tensor,pairs=pairs,digest=digest)
 (P/'depth.tmp.npz').replace(P/'depth.npz')
if __name__=='__main__':run()
