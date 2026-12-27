"""Bidirectional multi-document readers from metadata, with layer streaming for one GPU."""
import numpy as np,torch,json,gc,os,time,hashlib,concurrent.futures
import torch.nn.functional as F
from pathlib import Path
from safetensors.torch import load_file

def packs13(group,sizes,cfg):
    # Preserve input order inside each small inferred group. Unknowns are separate.
    groups={}
    for ix,c in enumerate(group):groups.setdefault(c,[]).append(ix)
    allrows=[]
    for indices in groups.values():
        stride=(len(indices)+3)//4
        for j in range(stride):
            rows=[];count=0
            for idx in indices[j::stride]:
                length=12+int(sizes[idx])
                if rows and count+length>1280:allrows.append(rows);count=0;rows=[]
                rows.append(idx);count+=length
            if rows:allrows.append(rows)
    def size(c):return len(cfg['header_ids'])+sum(int(sizes[i])+len(cfg['open_ids_list'][k])+len(cfg['close_ids']) for k,i in enumerate(c))
    batches=[];batch=[];total=0
    for c in sorted(allrows,key=lambda a:-size(a)):
        if total+size(c)>1280 and batch:batches.append(batch);total=0;batch=[]
        batch.append(c);total+=size(c)
    if batch:batches.append(batch)
    assert sorted(i for c in allrows for i in c)==list(range(len(sizes)))
    return batches

def encode13(batch,data,lens,cfg,dev):
    ids=[];group=[];pos=[];spans=[]
    for k,entries in enumerate(batch):
        start=len(ids);ids+=cfg['header_ids']
        for j,ix in enumerate(entries):
            ids+=cfg['open_ids_list'][j];b=len(ids);ids+=data[ix,:lens[ix]].tolist();e=len(ids)
            ids+=cfg['close_ids'];spans.append((ix,b,e,len(ids)-1))
        n=len(ids)-start
        group.extend([k]*n);pos.extend(range(n))
    c=torch.tensor(group,device=dev)
    return torch.tensor([ids],device=dev),torch.tensor([pos],device=dev),(c[:,None]==c)[None,None],spans

def merge13(layer,no,sd,factor):
    mods=dict(layer.named_modules());updated=0
    for k,A in sd.items():
        if '.lora_A.' not in k or f'layers.{no}.' not in k:continue
        part=k.split(f'layers.{no}.',1)[-1].split('.lora_A.',1)[0]
        w=mods[part].weight
        B=sd[k.replace('.lora_A.','.lora_B.')]
        assert A.shape[0]==32 and (B.shape[0],A.shape[1])==tuple(w.shape)
        w.add_((B.to(w.device,torch.float32)@A.to(w.device,torch.float32)*factor).to(w.dtype))
        updated+=1
    return updated

def forward13(m,z,pos,mask,layers,offset,cfg,spans,bank):
    rot=m.rotary_emb(z,pos)
    for num,layer in enumerate(layers,offset+1):
        z=layer(z,attention_mask=mask,position_ids=pos,position_embeddings=rot,use_cache=False)
        if isinstance(z,tuple):z=z[0]
        if num in cfg['layers']:
            feat=m.norm(z) if num==len(m.layers) else z
            v=feat[0].float()
            rows=np.array([p[0] for p in spans]);j=cfg['layers'].index(num)
            pooled=torch.stack([v[end] for _,_,_,end in spans]+[v[lo:hi].mean(0) for _,lo,hi,_ in spans])
            bank[rows,j]=pooled.reshape(2,len(rows),-1).transpose(0,1).cpu()
    return z

def classify13(cfg,heads,bank,batches):
    n=len(bank)
    blocks=[]
    for side,name in enumerate(['eos_norms','mean_norms']):
        for j in range(bank.shape[1]):
            key=f'{name}.{j}.'
            blocks.append(F.layer_norm(bank[:,j,side],(bank.shape[-1],),heads[key+'weight'].float(),heads[key+'bias'].float()))
    Z=torch.cat(blocks,1)*cfg['block_scale'];assert torch.isfinite(Z).all()
    cent=torch.zeros_like(Z);multi=np.zeros(n,bool)
    for batch in batches:
        for ids in batch:
            if len(ids)<2:continue
            val=Z[ids];diff=val-val.mean(0)
            if cfg.get('bessel_center'):diff*=float(len(ids)/(len(ids)-1))**.5
            cent[ids]=diff;multi[ids]=True
    def predict(v,k):return F.linear(v,heads[k+'.weight'].float(),heads[k+'.bias'].float()).numpy()
    return dict(plain=predict(Z,'plain'),center=predict(cent,'centered'),multi=multi)

@torch.inference_mode()
def inference13(tag,bundle,where,device='cuda'):
    from transformers import AutoModel
    started=time.time();where=Path(where)
    raw=json.load(open(where/tag/'meta.json'));cfg=raw['cfg']
    sizes=bundle[tag+'len'];data=bundle[tag];groups=bundle['g']
    assert cfg['cluster_cross_attn'] and cfg['is_bidirectional']
    packed=packs13(groups,sizes,cfg)
    print('B13 load',tag,len(sizes),len(packed),flush=True)
    base=where/(tag+'-base')
    model=AutoModel.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float16,attn_implementation='sdpa',device_map='cpu').eval()
    model.embed_tokens.to(device);model.rotary_emb.to(device);model.norm.to(device)
    heads=load_file(where/tag/'heads.safetensors');adapter=load_file(where/tag/'adapter_model.safetensors')
    n=len(model.layers);dim=model.config.hidden_size;assert n==40
    bank=torch.full((len(data),len(cfg['layers']),2,dim),float('nan'))
    ram=torch.cuda.get_device_properties(0).total_memory/2**30
    step=n if ram>=36 else 20 if ram>=20 else 14
    merged=0;temp=where/(tag+'-run');temp.mkdir(exist_ok=True)
    for left in range(0,n,step):
        right=min(n,left+step)
        layers=list(model.layers)[left:right];part=temp/f'bank-{right}.pt'
        if part.is_file():
            bank=torch.load(part,map_location='cpu',weights_only=True)
            for j in range(left,right):merged+=sum('.lora_A.' in k and f'layers.{j}.' in k for k in adapter)
            continue
        for j,layer in enumerate(layers,left):
            layer.to(device)
            count=merge13(layer,j,adapter,cfg['alpha']/cfg['r'])
            assert count==(7 if tag=='q14' else 4),(count,j)
            merged+=count
        print('B13 layers',tag,left,right,'LoRA',merged,flush=True)
        for i,batch in enumerate(packed):
            ids,pos,mask,spans=encode13(batch,data,sizes,cfg,device)
            if not left:z=model.embed_tokens(ids)
            else:z=torch.from_numpy(np.load(temp/f'{left}-{i}.npy')).to(device)
            z=forward13(model,z,pos,mask,layers,left,cfg,spans,bank)
            if right<n:np.save(temp/f'{right}-{i}.npy',z.cpu().numpy())
            if i%120==0:print('B13 step',tag,right,i,len(packed),int(time.time()-started),flush=True)
        assert torch.isfinite(bank[:,:sum(l<=right for l in cfg['layers'])]).all()
        torch.save(bank,temp/'stage.tmp');(temp/'stage.tmp').replace(part)
        for layer in layers:layer.to('meta')
        gc.collect();torch.cuda.empty_cache()
    assert merged==len(adapter)//2
    return dict(**classify13(cfg,heads,bank,packed),labels=raw['labels'],merged=merged,seconds=time.time()-started,peak=torch.cuda.max_memory_allocated()/2**20,device=torch.cuda.get_device_name())
