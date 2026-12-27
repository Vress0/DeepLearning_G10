"""Offline reader workers. Each worker has its own Python process and GPU lifetime."""
from pathlib import Path
import time,hashlib,json,os,sys,struct,importlib.util
import numpy as np
import torch,torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel,AutoTokenizer,AutoConfig,AutoModelForSequenceClassification
from scipy.special import softmax
QORDER=('gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','qwen3.8-max','glm-5.3','glm-5.3-flash','kimi-k3')
def unique(root,name,contains):
    a=[p for p in root.rglob(name) if contains in str(p)]
    assert len(a)==1,(name,contains,len(a))
    return a[0]
def sha256(f):
    with f.open('rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def mapped(x,model,labels):
    with np.load(model) as m:
        idx=[list(m['labels']).index(l) for l in labels]
        z=((x-m['mu'])/m['sd'])@m['w'].T+m['b']
        return z[:,idx]
def d_embed(repo,texts,device,bs=12):
    tok=AutoTokenizer.from_pretrained(repo,local_files_only=True,use_fast=False)
    enc=AutoModel.from_pretrained(repo,local_files_only=True,dtype=torch.float32).eval().to(device)
    ix=np.argsort([len(t) for t in texts],kind='stable')
    out=[]
    with torch.inference_mode():
        for i in range(0,len(ix),bs):
            batch=[texts[j] for j in ix[i:i+bs]]
            b=tok(batch,return_tensors='pt',max_length=384,truncation=True,padding=True).to(device)
            m=b.attention_mask[:,:,None]
            out.append(((enc(**b).last_hidden_state*m).sum(1)/m.sum(1)).cpu().numpy())
    return np.concatenate(out)[np.argsort(ix)]
def qmodel(root,home,labels,work):
    from transformers import BitsAndBytesConfig
    cfg=AutoConfig.from_pretrained(home,local_files_only=True)
    cfg.text_config.pad_token_id=248044
    cfg.text_config.use_cache=False
    cfg.num_labels=len(labels);cfg.problem_type='single_label_classification'
    cfg.architectures=['Qwen3_5ForSequenceClassification']
    cfg.quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True).to_dict()
    paths={}
    work.mkdir(exist_ok=True)
    for i in range(1,5):
        f=unique(root,f'model-{i:05d}-of-00004.safetensors','ntl-27b-nf4-shard'+str(i))
        dest=work/f.name
        if not dest.exists():dest.symlink_to(f)
        with f.open('rb') as h:
            n=struct.unpack('<Q',h.read(8))[0];assert n<64*2**20
            header=json.loads(h.read(n))
        for key in set(header)-{'__metadata__'}:
            assert key not in paths and 'visual.' not in key
            paths[key]=f.name
        print('shard',i,f.stat().st_size,sha256(f),flush=True)
    (work/'model.safetensors.index.json').write_text(json.dumps({'weight_map':paths,'metadata':{}}))
    cfg.save_pretrained(work)
    parent=AutoModelForSequenceClassification._model_mapping[type(cfg)]
    class Reader(parent):
        def __init__(self,config):
            super().__init__(config)
            if hasattr(self.model,'visual'):del self.model.visual
    prefix='model.language_model.'
    devices={prefix+'embed_tokens':0,prefix+'rotary_emb':0,prefix+'norm':1,'score':1}
    for i in range(cfg.text_config.num_hidden_layers):devices[prefix+'layers.'+str(i)]=int(i>=30)
    net,info=Reader.from_pretrained(work,config=cfg,local_files_only=True,dtype=torch.float16,device_map=devices,
        attn_implementation='sdpa',output_loading_info=True)
    assert net.is_loaded_in_4bit and not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),str(info)[:800]
    return net.requires_grad_(False).eval()
def mount(net,folder):
    f=folder/'adapter_model.safetensors'
    print('27B adapter',sha256(f),flush=True)
    cfg=json.loads((folder/'adapter_config.json').read_text())
    assert cfg['task_type']=='SEQ_CLS'
    if 'labels' in cfg:assert tuple(cfg['labels'])==QORDER
    w=load_file(str(f));scale=cfg['lora_alpha']/cfg['r']
    hooks=[]
    for key,a in w.items():
        if not key.endswith('.lora_A.weight'):continue
        b=w[key.replace('.lora_A.','.lora_B.')]
        name=key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        if name.startswith('model.layers.'):name='model.language_model.'+name[6:]
        layer=net.get_submodule(name)
        assert a.shape==(cfg['r'],layer.in_features) and b.shape==(layer.out_features,cfg['r'])
        def add(m,inputs,out,u=a.to(layer.weight.device,torch.float32),v=b.to(layer.weight.device,torch.float32)):
            return (out.float()+scale*F.linear(F.linear(inputs[0].float(),u),v)).to(out.dtype)
        hooks.append(layer.register_forward_hook(add))
    assert len(hooks)>0 and len(hooks)*2+1==len(w)
    return w['base_model.model.score.weight'].to('cuda:1',torch.float32),hooks
@torch.inference_mode()
def qreader(root,home,texts,labels,work):
    net=qmodel(root,home,labels,work)
    folder=unique(root,'adapter_model.safetensors','e162_adapter/').parent
    head,hooks=mount(net,folder)
    tok=AutoTokenizer.from_pretrained(home,local_files_only=True)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    seq=[x or [tok.eos_token_id] for x in tok(texts,add_special_tokens=True,truncation=True,max_length=512)['input_ids']]
    order=np.argsort([-len(x) for x in seq],kind='stable')
    y=np.empty((len(seq),18))
    offset=0;bs=6
    print('27B ready',len(hooks),len(seq),sum(map(len,seq)),flush=True)
    try:
        while offset<len(seq):
            ix=order[offset:offset+bs]
            b=tok.pad({'input_ids':[seq[i] for i in ix]},padding=True,return_tensors='pt')
            try:
                h=net.model.language_model(input_ids=b.input_ids.to('cuda:0'),attention_mask=b.attention_mask.to('cuda:0'),use_cache=False).last_hidden_state
                last=h[torch.arange(len(ix),device=h.device),(b.attention_mask.sum(1)-1).to(h.device)]
                z=F.linear(last.to(head.device,head.dtype),head).cpu().numpy()
                assert np.isfinite(z).all()
                y[ix]=z[:,[QORDER.index(x) for x in labels]]
                offset+=len(ix)
                if offset%120==0:print('27B',offset,flush=True)
            except torch.cuda.OutOfMemoryError:
                if bs==1:raise
                bs=max(1,bs//2);torch.cuda.empty_cache()
    finally:
        for h in hooks:h.remove()
    return y
def module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def likelihood(root,kit,texts,labels,limit,hashes):
    from tokenizers import Tokenizer
    files={name:unique(root,name,'name-that-llm-pipeline-code/') for name in hashes}
    for name,f in files.items():assert sha256(f)==hashes[name],name
    gr=module(files['glm_reader.py']);stats=module(files['pbfeat.py'])
    roots=sorted({p.parent for p in root.rglob('layer_*.safetensors') if 'ntl-glm53-int4-store' in str(p)})
    assert len(roots)==6,len(roots)
    base=next(f for f in roots if (f/'config.json').is_file())
    cfg=gr.GCfg(json.loads((base/'config.json').read_text()))
    assert cfg.L==78
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    prefix=[int(i) for i in files['glm_prefix_ids.txt'].read_text().split()]
    seq=[];idx=[];tokens=0
    for i,x in enumerate(texts):
        row=tok.encode(x,add_special_tokens=False).ids[:512]
        if not row or tokens+len(row)+1>limit:continue
        tokens+=len(row)+1;seq.append([prefix[-1]]+row);idx.append(i)
    if not seq: return np.empty((0,18)),np.array([],int),np.empty((0,32))
    store=gr.Store([str(f) for f in roots],threads=32,piece_mb=8)
    load=[0,0];parts=[[],[]]
    for j in sorted(range(len(seq)),key=lambda i:-len(seq[i])):
        d=int(load[0]>load[1]);load[d]+=len(seq[j]);parts[d].append(j)
    print('GLM',len(seq),load,sha256(base/'tokenizer.json'),flush=True)
    groups=[('cuda:'+str(d),[seq[j] for j in batch]) for d,batch in enumerate(parts) if batch]
    with torch.no_grad():results=gr.run_groups(store,cfg,prefix[:-1],groups,chunk=16,sub=4,stats_every=6,log=lambda t:print(t,flush=True))
    cols=np.load(kit/'GLMfull.npz')['columns']
    X=np.zeros((len(seq),len(cols)))
    for rows,result in zip(parts,results):
        for j,r in enumerate(rows):
            raw=np.column_stack([result[n][j] for n in ('logp','ent','m2','top1')]).astype(float)
            raw[:,:3]=np.round(raw[:,:3],5);raw[:,3]=1-raw[:,3]
            features={**stats.one(raw,len(texts[idx[r]])),**stats.single_extra(raw)}
            X[r]=[features[c.split(':')[-1]] for c in cols]
    return mapped(X,kit/'GLMfull.npz',labels),np.array(idx),X
def worker():
    start=time.monotonic()
    job=json.loads(Path(sys.argv[1]).read_text())
    root=Path('/kaggle/input');kit=Path(job['kit']);tmp=Path(job['tmp'])
    x=job['texts'];labels=job['labels'];kind=job['kind']
    idx=np.arange(len(x));raw=np.zeros(0)
    if kind=='D':
        raw=d_embed(tmp/'d11',x,'cuda:0')
        z=mapped(raw,kit/'Dfull.npz',labels)
    elif kind=='Q':
        z=qreader(root,tmp/'q27',x,labels,tmp/'base')
    elif kind=='G':
        z,idx,raw=likelihood(root,kit,x,labels,job['limit'],job['hashes'])
    else:raise ValueError(kind)
    assert z.shape==(len(idx),18) and np.isfinite(z).all()
    elapsed=time.monotonic()-start
    peak=[torch.cuda.max_memory_allocated(j)//2**20 for j in range(torch.cuda.device_count())]
    print(kind,'elapsed',elapsed,'peak',peak,flush=True)
    np.savez(tmp/(kind+'.npz'),z=z,idx=idx,raw=raw,elapsed=elapsed,peak=peak)
if __name__=='__main__':worker()
