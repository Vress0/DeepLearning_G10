"""Frozen features from vetted HF safetensors. Checkpoint each batch before scoring."""
import time,sys,hashlib,json
from pathlib import Path
import numpy as np
import study as s
import torch
from transformers import AutoModel,AutoTokenizer,AutoModelForCausalLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from round2 import cached
base=s.P/'backbones'
torch.set_num_threads(3)
device='mps' if torch.backends.mps.is_available() and '--cpu' not in sys.argv else 'cpu'
def pos():
    import nltk
    nltk.data.path.insert(0,str(s.P/'nltk'))
    lines=[nltk.tokenize.wordpunct_tokenize(t) for t in s.txt]
    tags=np.array([' '.join(p for w,p in row) for row in nltk.pos_tag_sents(lines)])
    return s.ngram(tags,'word',(1,3))
def score_lm(net,ids,mask,byte_lengths):
    out=net(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,:-1]
    y=ids[:,1:]
    rows=[]
    for i,n in enumerate(mask.sum(1).tolist()):
        logits=out[i,:n-1].float()
        target=logits.gather(1,y[i,:n-1,None])
        nll=(torch.logsumexp(logits,1)-target[:,0]).cpu().numpy()
        rank=(1+(logits>target).sum(1)).cpu().numpy()
        mid=max(1,len(rank)//2)
        rows.append([nll.mean(),nll.sum()/byte_lengths[i],nll.std(),*np.percentile(nll,[10,50,90]),nll[:mid].mean(),nll[mid:].mean(),np.log(rank).mean(),(rank==1).mean(),(rank>=100).mean()])
    return np.array(rows)
@torch.inference_mode()
def extract(name):
    started=time.monotonic();lm=name.startswith('Smol')
    model=base/name
    info=json.loads((model/'info.json').read_text())
    rev=hashlib.sha256((s.fingerprint+s.sha(__file__)+info['sha']).encode()).hexdigest()[:16]
    folder=s.P/'batches'/rev
    folder.mkdir(parents=True,exist_ok=True)
    result=s.P/(name+'-'+rev+'.npz')
    if result.exists():
        with np.load(result) as x:
            assert np.array_equal(x['ids'],s.data.id)
            return x['z'],float(x['seconds'])
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    net=(AutoModelForCausalLM if lm else AutoModel).from_pretrained(model,use_safetensors=True,local_files_only=True,attn_implementation='sdpa',dtype=torch.float32).to(device).eval().requires_grad_(False)
    order=np.argsort(list(map(len,s.txt)),kind='stable');vec=[]
    for offset in range(0,len(order),8):
        ix=order[offset:offset+8]; file=folder/f'{offset}.npy'
        if file.exists():vec.append(np.load(file));continue
        b=tok(s.txt[ix].tolist(),truncation=True,max_length=384,padding=True,add_special_tokens=not lm,return_tensors='pt')
        ids,mask=b.input_ids.to(device),b.attention_mask.to(device)
        if lm:
            # Predict each observed token given its prefix. No BOS, EOS, padding or first-token target.
            lengths=[len(tok.decode(a[1:n],clean_up_tokenization_spaces=False).encode()) for a,n in zip(b.input_ids,b.attention_mask.sum(1))]
            z=score_lm(net,ids,mask,lengths)
        else:
            out=net(input_ids=ids,attention_mask=mask,output_hidden_states=True)
            valid=mask[:,:,None]
            pool=lambda x:((x*valid).sum(1)/valid.sum(1)).cpu().numpy()
            z=np.stack((pool(out.last_hidden_state),out.last_hidden_state[:,0].cpu().numpy(),pool(out.hidden_states[len(out.hidden_states)//2])),1)
        assert np.isfinite(z).all()
        with file.with_suffix('.partial').open('wb') as f:np.save(f,z)
        file.with_suffix('.partial').replace(file)
        vec.append(z)
        if offset%160==0:print(name,device,offset,round(time.monotonic()-started,1),flush=True)
    z=np.concatenate(vec)[np.argsort(order)];seconds=time.monotonic()-started
    np.savez_compressed(result,z=z,ids=s.data.id.to_numpy(str),seconds=seconds)
    return z,seconds
def run(name):
    if name=='pos':
        s.record('B00','POS tag grams',pos,'T00',params='NLTK averaged perceptron 1..3')
        return
    z,sec=extract(name)
    if name.startswith('Smol'):
        for j,cols in enumerate([[0],[1],list(range(11))]):
            s.record('B1'+str(j),'Smol '+['token NLL','byte NLL','rank and segments'][j],lambda:s.dense(z[:,cols]),'B10' if j else 'C04',params='fp32 384 shared extraction',cost=sec)
        s.record('B13','Smol + 122',lambda:s.dense(np.column_stack((z,s.ds.blocks['122']))),'H01')
    else:
        prefix='B2' if name.startswith('roberta') else 'B3'
        for j,key in enumerate(('mean','CLS','mid mean')):
            s.record(prefix+str(j),name+' '+key,lambda:s.dense(z[:,j]),prefix+'0' if j else 'H02',params='fp32 384 shared extraction',cost=sec)
        s.record(prefix+'3',name+' + style',lambda:s.dense(np.column_stack((z[:,0],s.ds.blocks['122']))),prefix+'0')
if __name__=='__main__':
    s.setup()
    for name in sys.argv[1:]:
        if not name.startswith('-'):run(name)
