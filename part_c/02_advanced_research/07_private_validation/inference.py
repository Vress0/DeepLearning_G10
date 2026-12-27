"""G10 V10: independent multi-depth readers. Runs with Kaggle Internet disabled."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import json,gc,time,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_softmax,softmax
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig,AutoTokenizer,AutoModel
START=time.monotonic()
LABELS=('claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max')
INSTRUCTION='Instruct: Identify the language model that generated the text based on its writing style.\nQuery: '
def need(ok,reason):
    if not ok: raise ValueError(reason)
def locate(root,pattern,includes=()):
    hits=[p for p in root.rglob(pattern) if all(s in p.as_posix().lower() for s in includes)]
    need(len(hits)==1,('input ambiguity',pattern,includes,len(hits)))
    return hits[0]
def clear():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
def tokenize(tok,texts,native):
    if not native:
        return [r or [tok.eos_token_id] for r in tok(texts,truncation=True,max_length=384)['input_ids']]
    seq=tok([INSTRUCTION+t for t in texts],truncation=True,max_length=511,add_special_tokens=False)['input_ids']
    return [row+[151643] for row in seq]
def head_features(hs,mask,state,native):
    taps=[3,6,9,12,18,24,30,36] if native else [2,4,6,8,12,16,20,24]
    result=[]
    for j,i in enumerate(taps):
        x=hs[i]; m=mask.to(x.device)
        if native:
            pooled=x[torch.arange(x.shape[0],device=x.device),m.sum(1)-1].float()
            if i==36:pooled=F.normalize(pooled,dim=1)
        else:
            valid=m.clone()
            valid[:,0]=(valid.sum(1)==1).long()
            pooled=(x.float()*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        norm=F.layer_norm(pooled.cpu(),(pooled.shape[1],),state[f'norms.{j}.weight'].float(),state[f'norms.{j}.bias'].float())
        result.append(norm)
    return torch.cat(result,dim=1)
def bind(net,state,scale):
    # Scoped, additive hooks avoid accumulating half-precision merge/unmerge roundoff across folds.
    modules=dict(net.named_modules());handles=[]
    def attach(layer,a,b):
        device=layer.weight.device
        dtype=layer.weight.dtype
        a,b=a.to(device,dtype),b.to(device,dtype)
        def update(_,args,out):
            delta=F.linear(F.linear(args[0].to(dtype),a),b)
            return out.add(delta.to(out.dtype),alpha=scale)
        return layer.register_forward_hook(update)
    try:
        for k,a in state.items():
            if '.lora_A.' not in k:continue
            name=k.split('.lora_A.')[0].split('base_model.model.')[-1]
            options=[name,name.removeprefix('model.'),'model.'+name]
            layer=next((modules[o] for o in options if o in modules),None)
            need(layer is not None,'missing projection '+name)
            b=state[k.replace('.lora_A.','.lora_B.')]
            need(a.shape[1]==layer.in_features and b.shape==(layer.out_features,a.shape[0]),'adapter mismatch')
            handles.append(attach(layer,a,b))
        need(len(handles)>0,'No LoRA projections found')
        return handles
    except Exception:
        for h in handles:h.remove()
        raise
def read_adapter(path,native):
    if native:
        return load_file(str(path/'trainables.safetensors')),2.
    cfg=json.loads((path/'adapter_config.json').read_text())
    h=torch.load(path/'heads.pt',map_location='cpu',weights_only=True)
    h.update(load_file(str(path/'adapter_model.safetensors')))
    return h,cfg['lora_alpha']/cfg['r']
@torch.inference_mode()
def score(net,seq,pad,state,native,bs):
    order=np.argsort([len(s) for s in seq],kind='stable')
    pred=np.empty((len(seq),18),np.float32)
    device=net.get_input_embeddings().weight.device
    def batch(ix):
        ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(seq[j],dtype=torch.long) for j in ix],batch_first=True,padding_value=pad)
        mask=(torch.arange(ids.shape[1])[None,:]<torch.tensor([len(seq[j]) for j in ix])[:,None]).long()
        output=net(input_ids=ids.to(device),attention_mask=mask.to(device),use_cache=False,output_hidden_states=True,return_dict=True)
        z=head_features(output.hidden_states,mask,state,native)
        return F.linear(z,state['plain.weight'].float(),state['plain.bias'].float()).numpy()
    offset=0
    while offset<len(seq):
        if time.monotonic()-START>8.25*3600:raise TimeoutError('runtime guard')
        ix=order[offset:offset+bs]
        try:
            a=batch(ix)
            if not np.isfinite(a).all():
                net.to(dtype=torch.bfloat16)
                try:a=batch(ix)
                finally:net.to(dtype=torch.float16)
            need(np.isfinite(a).all(),'nonfinite logits')
            pred[ix]=a
            offset+=len(ix)
        except torch.cuda.OutOfMemoryError:
            if bs<=1: raise
            bs=max(1,bs//2);clear()
    return log_softmax(pred.astype(float),axis=1)
def run_model(root,kind,texts):
    native=kind=='native'
    size={'native':'8b','q14v5':'14b-base','q8v5':'8b-base'}[kind]
    family='qwen-3-embedding' if native else 'qwen-3'
    base=locate(root,'config.json',('/'+family+'/','/'+size+'/')).parent
    if native:
        home=locate(root,'manifest.json',('/native-assets/',)).parent
        need(tuple(json.loads((home/'manifest.json').read_text())['classes'])==LABELS,'native class map')
        paths=[home/f'fold{i}' for i in range(5)]
    else:
        home=locate(root,'heads.pt',('/'+kind+'/',)).parent.parent
        paths=[home/kind]+[home/(kind+f'_f{i}') for i in range(5)]
    cfg=AutoConfig.from_pretrained(base,local_files_only=True)
    keep={'native':36,'q14v5':27,'q8v5':24}[kind]
    cfg.num_hidden_layers=keep
    if getattr(cfg,'layer_types',None) is not None:cfg.layer_types=cfg.layer_types[:keep]
    cfg.use_cache=False
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    seq=tokenize(tok,texts,native)
    print(kind,'load',len(seq),'rows',sum(map(len,seq)),'tokens',flush=True)
    mem={i:int(torch.cuda.get_device_properties(i).total_memory*.84) for i in range(torch.cuda.device_count())}
    mem['cpu']='12GiB'
    net=AutoModel.from_pretrained(base,config=cfg,local_files_only=True,torch_dtype=torch.float16,
            device_map='auto',max_memory=mem,attn_implementation='sdpa').eval().requires_grad_(False)
    need(all(w.device.type=='cuda' for w in net.parameters()),'model offloaded, need two GPUs')
    scores=[]
    sanity=tokenize(tok,['Short.', 'A test with — punctuation.\n'*80, '分段 ① '*200,
                         ' **text**  '*90,'long ' * 900,'A single sentence.'],native)
    for path in paths:
        if scores and time.monotonic()-START>7.75*3600:break
        weights,scale=read_adapter(path,native)
        handles=bind(net,weights,scale)
        try:
            if not scores:
                probe=score(net,sanity,tok.pad_token_id,weights,native,6)
                need(probe.shape==(len(sanity),18) and np.isfinite(probe).all(),'padding probe')
                print(kind,'checked variable length batch',max(map(len,sanity)),flush=True)
            pred=score(net,seq,tok.pad_token_id,weights,native,6 if kind!='q8v5' else 10)
            scores.append(pred)
        except TimeoutError:
            if not scores:raise
            break
        finally:
            for h in handles:h.remove()
            del weights,handles
            clear()
        print(kind,path.name,'completed',round(time.monotonic()-START,1),flush=True)
    return np.mean(scores,axis=0),len(scores)
def combine(parts):
    weight={'native':1.,'q14v5':.25,'q8v5':.15}
    need(bool(parts) and set(parts)<=set(weight),'unexpected components')
    z=sum(weight[k]*a for k,a in parts.items())
    need(z.ndim==2 and z.shape[1]==18 and np.isfinite(z).all(),'bad output')
    return softmax(z,axis=1)
def write_submission(test,sample,probs,destination):
    need(list(sample)==['id','model'] and list(test)==['id','text'],'schema')
    need(len(test)>0 and test.id.is_unique and sample.id.is_unique and set(sample.id)==set(test.id),'ID mismatch')
    need(probs.shape==(len(test),18) and np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1),'probabilities')
    out=sample[['id']].copy()
    out['model']=out.id.map(dict(zip(test.id,np.array(LABELS)[probs.argmax(1)]))).astype(sample.model.dtype)
    need(out.model.isin(LABELS).all() and not out.isna().any().any(),'invalid label')
    out.to_parquet(destination,index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(destination),out,check_dtype=True)
    return out
def read_inputs(comp):
    # Only test.csv is required during a hidden rerun. The sample may be absent
    # or still refer to the three interactive examples.
    test=pd.read_csv(comp/'test.csv',dtype=str,keep_default_na=False,usecols=['id','text'])[['id','text']]
    need(len(test)>0 and test.id.is_unique and test.id.ne('').all(),'invalid test IDs')
    sample_file=comp/'sample_submission.parquet'
    sample=test[['id']].copy()
    sample['model']=pd.Series(index=sample.index,dtype=test.id.dtype)
    if sample_file.is_file():
        example=pd.read_parquet(sample_file)
        if (list(example)==['id','model'] and example.id.is_unique
            and len(example)==len(test) and set(example.id)==set(test.id)):
            sample=example
    if (comp/'train.csv').is_file():
        need(set(pd.read_csv(comp/'train.csv',usecols=['model']).model)==set(LABELS),'label order')
    return test,sample

def main(root=Path('/kaggle/input'),work=Path('/kaggle/working')):
    need(torch.cuda.is_available(),'select T4 x2')
    torch.manual_seed(42);np.random.seed(42)
    comp=locate(root,'test.csv',('/name-that-llm/',)).parent
    test,sample=read_inputs(comp)
    print('devices',torch.cuda.device_count(),'test shape',test.shape,flush=True)
    parts={};runs={};skipped={}
    for model in ('native','q14v5','q8v5'):
        if parts and time.monotonic()-START>7.5*3600:break
        clear()
        try:
            parts[model],runs[model]=run_model(root,model,test.text.tolist())
        except TimeoutError:
            if not parts:raise
            break
        except (RuntimeError,ValueError,OSError,KeyError) as err:
            skipped[model]=type(err).__name__
            print('branch unavailable',model,type(err).__name__,flush=True)
            if not parts and model=='q8v5':raise
        finally:clear()
    need(bool(parts),'no complete branch')
    out=write_submission(test,sample,combine(parts),work/'submission.parquet')
    report=dict(count=len(out),runs=runs,skipped=skipped,elapsed=time.monotonic()-START,peak_gpu_mib=[torch.cuda.max_memory_allocated(i)//1048576 for i in range(torch.cuda.device_count())],labels=LABELS)
    (work/'validation.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
