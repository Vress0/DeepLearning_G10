"""GPU likelihood reference without source tags, first 192 tokens per tokenizer. No labels as input."""
from kimi_run12 import *
import time
def reader(model,tokens,device):
 import torch
 pad=151643
 with torch.inference_mode():
    ids=torch.tensor([[pad]+list(t)+[pad]*(max(map(len,tokens))-len(t)) for t in tokens],device=device)
    hidden=model.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
    y=ids[:,1:].reshape(-1,1)
    rows=[]
    for loc,b in enumerate(hidden.reshape(-1,hidden.size(-1)).split(128)):
        lp=model.lm_head(b).float().log_softmax(-1)
        actual=y[128*loc:128*loc+len(b)]
        prob=lp.exp();is_top=(lp.argmax(1,keepdim=True)==actual).float()
        rows.append(torch.cat([lp.gather(1,actual),-(prob*lp).sum(1,keepdim=True),(prob*lp.square()).sum(1,keepdim=True),is_top],1).cpu().numpy())
    pred=np.concatenate(rows).reshape(len(tokens),-1,4)
    out=np.zeros((len(tokens),192,4),dtype='f')
    for i,t in enumerate(tokens):out[i,:len(t)]=pred[i,:len(t)]
    assert np.isfinite(out).all()
    return out
def loadtext():
 tr=pd.read_csv(P/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False).set_index('id')
 ex=pd.read_csv(next(OLD.glob('data/*13k*/train_competition_format.csv')),dtype=str,keep_default_na=False).set_index('id')
 return pd.concat([tr.text,ex.loc[selection()[1]].text])
def make():
 from transformers import AutoModelForCausalLM
 from tokenizers import Tokenizer
 import torch
 base=P/'Qwen3-4B-Base'
 t=loadtext();assert t.index.is_unique
 cache=P/('ref4-'+h(sha(Path(__file__))+t.to_csv()+json.load(open(P/'q4.json'))['sha'])[:14]);cache.mkdir(exist_ok=True)
 tok=Tokenizer.from_file(str(base/'tokenizer.json'))
 seq=[x.ids[:192] for x in tok.encode_batch(t.tolist(),add_special_tokens=False)]
 order=np.argsort(list(map(len,seq)),kind='stable')
 model=None;start=time.monotonic();y=np.zeros((len(t),192,4),dtype='f')
 for j in range(0,len(order),8):
    i=order[j:j+8]
    f=cache/f'{j}.npy'
    if not f.exists():
        if model is None:model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.float16,local_files_only=True,attn_implementation='sdpa').eval().to('mps')
        tmp=f.with_suffix('.tmp.npy');np.save(tmp,reader(model,[seq[v] for v in i],'mps'));tmp.replace(f)
    y[i]=np.load(f)
    if not j%80:print(j,len(y),round(time.monotonic()-start,2))
 np.savez_compressed(P/'ref4.npz',ids=t.index.to_numpy(str),token=y)
if __name__=='__main__':make()
