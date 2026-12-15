"""Offline 1.5B next-token traces. Records no token IDs and can resume by chunk."""
import argparse
import time
from hashlib import sha256
import numpy as np
import pandas as pd
import torch
from inputs import LAB, HERE, PRIV, PUB, RAW, digest, require, write

MODEL=LAB/'local/v5model'
DEST=PRIV/'traces'


@torch.inference_mode()
def token_rows(logits,target):
    z=logits.float()
    gold=z.gather(1,target[:,None])
    # Rank one includes tied maxima. Gap measures the top logit minus the true one.
    rank=(z>gold).sum(1).float()+1
    lp=z.log_softmax(1)
    return torch.stack((-lp.gather(1,target[:,None]).flatten(),-(lp.exp()*lp).sum(1),
                        rank,z.amax(1)-gold.flatten()),1)


def aggregates(trace):
    def dynamics(v):
        parts=np.array_split(v,3)
        delta=np.diff(v)
        vv=v-v.mean()
        return [*np.quantile(v,[.10,.25,.50,.75,.95,.99]),np.mean(abs(delta)),
                np.dot(vv[:-1],vv[1:])/max(1e-9,np.dot(vv,vv)),
                *[a.mean() for a in parts],parts[2].mean()-parts[0].mean(),
                np.std([p.mean() for p in np.array_split(v,5)])]
    require(len(trace)>=5 and np.isfinite(trace).all(),'invalid token trace')
    loss,ent,rank,gap=trace.astype(float).T
    out={}
    for name,x in [('nll',loss),('ent',ent)]:
        keys=['p10','p25','median','p75','p95','p99','mean_abs_step','acf1',
              'begin','middle','end','end_minus_begin','segment_sd']
        out.update({name+'_'+k:v for k,v in zip(keys,dynamics(x)) if name+'_'+k!='nll_p90'})
    centered=(loss-loss.mean())/max(1e-9,loss.std())
    out.update(nll_skew=np.mean(centered**3),nll_excess=np.mean(centered**4)-3,
               ent_sd=ent.std(),rank_mean=rank.mean(),logrank_mean=np.log(rank).mean(),
               top3=(rank<=3).mean(),top5=(rank<=5).mean(),top20=(rank<=20).mean(),
               mean_gold_gap=gap.mean(),very_likely=(loss < np.log(2)).mean(),
               very_unlikely=(loss > np.log(1000)).mean())
    return out


@torch.inference_mode()
def extract(model,seq,device,pad):
    batch=len(seq)
    width=max(map(len,seq))
    ids=torch.full((batch,width),pad,dtype=torch.long)
    for j,s in enumerate(seq):
        ids[j,:len(s)]=torch.tensor(s)
    # Right padding is strictly after the valid causal positions.
    ids=ids.to(device)
    h=model.model(input_ids=ids,use_cache=False).last_hidden_state
    states=torch.cat([h[j,:len(s)-1] for j,s in enumerate(seq)])
    targets=torch.cat([ids[j,1:len(s)] for j,s in enumerate(seq)])
    parts=[]
    for k in range(0,len(states),256):
        logits=model.lm_head(states[k:k+256])
        parts.append(token_rows(logits,targets[k:k+256]))
    return torch.cat(parts).cpu().numpy()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true',help='Only run the first 64 documents')
    args=parser.parse_args()
    t=time.monotonic()
    d=pd.read_csv(RAW,dtype=str)
    require(len(d)==2699 and d.id.is_unique,'train version')
    device='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float32 if device=='cpu' else torch.float16
    opts=dict(local_files_only=True,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(str(MODEL),**opts)
    seq=tok(d.text.tolist(),truncation=True,max_length=512,add_special_tokens=False)['input_ids']
    order=np.argsort(list(map(len,seq)),kind='stable')
    stamp=sha256()
    for path in [MODEL/'model.safetensors',MODEL/'config.json',MODEL/'tokenizer.json',RAW,HERE/'analysis/token_features.py']:
        with path.open('rb') as f:
            for block in iter(lambda:f.read(2**20),b''):
                stamp.update(block)
    stamp.update(f'{device}:{dtype}:{torch.__version__}'.encode())
    signature=stamp.hexdigest()
    DEST.mkdir(parents=True,exist_ok=True)
    print(device,dtype,len(seq),min(map(len,seq)),max(map(len,seq)),signature,flush=True)
    model=None
    features,checks=[],[]
    for start in range(0,len(order),64):
        idx=order[start:start+64]
        path=DEST/f'{signature[:12]}_{start}.npz'
        expected=d.id.iloc[idx].to_numpy(str)
        sizes=np.array([len(seq[k])-1 for k in idx])
        if not path.exists():
            if model is None:
                model=AutoModelForCausalLM.from_pretrained(str(MODEL),dtype=dtype,use_safetensors=True,
                                                           **opts).eval().requires_grad_(False).to(device)
            bs=min(16,max(1,1536//(sizes.max()+1)))
            values=np.vstack([extract(model,[seq[i] for i in idx[j:j+bs]],device,tok.pad_token_id)
                              for j in range(0,len(idx),bs)])
            require(np.isfinite(values).all() and values.shape==(sizes.sum(),4),'invalid traces')
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,signature=signature,ids=expected,values=values)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as pack:
            require(signature==str(pack['signature']) and np.array_equal(pack['ids'],expected),'stale trace')
            traces=np.split(pack['values'],sizes.cumsum()[:-1])
        for i,trace in zip(idx,traces):
            features.append(dict(id=d.id.iloc[i],**aggregates(trace)))
            loss,ent,r,_=trace.T
            checks.append(dict(id=d.id.iloc[i],nll=loss.mean(),nll_std=loss.std(),nll_p90=np.quantile(loss,.9),
                               entropy=ent.mean(),top1=(r==1).mean(),top10=(r<=10).mean()))
        print(len(features),'/',len(d),'elapsed',round(time.monotonic()-t,1),flush=True)
        if args.pilot:
            break
    old=pd.read_csv(LAB/'local/g10_qwen_features.csv').set_index('id').drop(columns='input_sha256')
    now=pd.DataFrame(checks).set_index('id')
    ref=old.loc[now.index]
    delta=(ref-now).abs()
    stats=pd.DataFrame(dict(mean_abs=delta.mean(),p95_abs=delta.quantile(.95),max_abs=delta.max(),
                            corr=ref.corrwith(now)))
    print(stats.round(5))
    if args.pilot:
        return
    require(set(now.index)==set(old.index) and stats['corr'].min()>.95,'reference mismatch')
    write(stats,PUB/'token_precision.csv',index=True)
    write(pd.DataFrame(features),PRIV/'new_tokens.csv')
    write(now,PRIV/'token_controls.csv',index=True)


if __name__=='__main__':
    main()
