"""Fold-isolated low-rank training on the local GPU. One checkpoint lineage per fold."""
from lora_data13 import *
from torch import nn
import torch.nn.functional as F
import math,json
SEED=43812
EPOCHS=2
class LowRank(nn.Module):
    def __init__(self,base,rank=16):
        super().__init__();self.base=base
        self.a=nn.Linear(base.in_features,rank,bias=False)
        self.b=nn.Linear(rank,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+(2*self.b(self.a(x.float()))).to(x.dtype)
class Reader(nn.Module):
    def __init__(self):
        super().__init__();m=load_model()
        self.layers=m.layers[18:26];self.rot=m.rotary_emb
        for layer in self.layers:
            for w in ('q_proj','v_proj','o_proj'):
                setattr(layer.self_attn,w,LowRank(getattr(layer.self_attn,w)))
        self.head=nn.Sequential(nn.LayerNorm(5120),nn.Dropout(.15),nn.Linear(5120,18))
        self.to('mps')
    def forward(self,x,lens,meta):
        pos=torch.arange(x.size(1),device=x.device)[None,:]
        rope=self.rot(x,pos);mask=attend(lens,x.size(1),x.device)
        for layer in self.layers:
            x=layer(x,attention_mask=mask,position_ids=pos,position_embeddings=rope,use_cache=False)
        v=F.normalize(x.float(),dim=-1,eps=1.e-6)
        # Normalize the document's mean and end-of-passage representations independently.
        z=torch.stack([torch.cat([F.normalize(v[b,s:e].mean(0),dim=0),v[b,e]]) for b,_,s,e in meta])
        return self.head(z)
def live(model):
    return {k:w for k,w in model.named_parameters() if w.requires_grad}
def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in live(model).items()}
def restore(model,state):
    assert set(state)==set(live(model))
    with torch.no_grad():
        for k,w in live(model).items():w.copy_(state[k])
def batches(entries,seed):
    rng=np.random.default_rng(seed)
    chunks=[];batch=[];length=0
    for a in entries:
        if batch and (len(batch)+1)*max(length,a[3])>960:
            chunks.append(batch);batch=[];length=0
        length=max(a[3],length);batch.append(a)
    if batch:chunks.append(batch)
    rng.shuffle(chunks)
    return chunks
def data(batch):
    files={};meta=[];x=np.zeros((len(batch),max(a[3] for a in batch),2560),'f2')
    for i,(ref,b,n,length,j) in enumerate(batch):
        if ref not in files:
            with np.load(root/'train'/f'{ref}.npz') as src:files[ref]=(src['x'],src['meta'])
        h,m=files[ref];v=m[m[:,0]==b].copy();v[:,0]=i
        assert len(v)==n
        x[i,:length]=h[b,:length];meta.extend(v)
    return torch.tensor(x,device='mps'),np.array([a[3] for a in batch]),np.array(meta)
def write(path,state):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)
def run(pretrained=None):
    target_root=root if pretrained is None else pretrained.parent
    source=Path(__file__) if pretrained is not None else P/"source-original/lora_fit13.py"
    groups,_=train_groups();index=np.load(root/'train/index.npz')
    key=hashlib.sha256((str(index['digest'])+sha(source)+('' if pretrained is None else sha(pretrained))+sha(D/'assets/name-that-llm/train.csv')).encode()).hexdigest()
    torch.manual_seed(SEED)
    model=Reader()
    if pretrained is not None:
        state=torch.load(pretrained,map_location="cpu",weights_only=True)
        assert state["labels"]==ds.l.tolist()
        restore(model,state["state"])
    init=snapshot(model);print('trainable',len(init),sum(a.numel() for a in init.values()),key)
    pars=live(model)
    for fold in range(5):
        target=target_root/f'fold-{fold}.pt';resume=target_root/f'step-{fold}.pt'
        if target.exists():
            assert torch.load(target,map_location='cpu',weights_only=True)['digest']==key
            continue
        torch.manual_seed(SEED+fold+1);restore(model,init);model.train()
        train=[j for j in index['index'] if ds.fold[groups[j[-1]][0]]!=fold]
        allids=np.concatenate([groups[j[-1]] for j in train])
        assert np.all(np.bincount(allids,minlength=len(ds.ids))==4*(ds.fold!=fold))
        assert not set(ds.groups[allids])&set(ds.groups[ds.fold==fold])
        scheduled=[]
        for epoch in range(EPOCHS):
            acc=[];count=0
            for batch in batches(train,SEED+fold*10+epoch):
                count+=sum(int(z[2]) for z in batch);acc.append(batch)
                if count>=28:scheduled.append((acc,count));acc=[];count=0
            if acc:scheduled.append((acc,count))
        n=len(scheduled)
        opt=torch.optim.AdamW([dict(params=[v for k,v in pars.items() if not k.startswith('head')]),dict(params=list(model.head.parameters()))],lr=.0002,weight_decay=.01,foreach=False)
        start=0;history=[]
        if resume.exists():
            ck=torch.load(resume,map_location='cpu',weights_only=True);assert ck['digest']==key and ck['fold']==fold
            restore(model,ck['state']);opt.load_state_dict(ck['opt']);start=ck['step'];history=ck['history']
            torch.set_rng_state(ck['rng']);torch.mps.set_rng_state(ck['mps'])
        tick=time.time()
        for it in range(start,n):
            batches_i,total=scheduled[it]
            factor=min(1,(it+1)/max(1,.08*n))*(.15+.85*.5*(1+math.cos(math.pi*it/n)))
            for group,lr in zip(opt.param_groups,[.00018,.0007]):group['lr']=lr*factor
            opt.zero_grad(set_to_none=True);loss=0.;hit=0
            for batch in batches_i:
                x,lens,meta=data(batch);y=ds.y[meta[:,1]]
                assert not np.any(ds.fold[meta[:,1]]==fold)
                val=model(x,lens,meta)
                term=F.cross_entropy(val,torch.tensor(y,device='mps',dtype=torch.long),label_smoothing=.04,reduction='sum')/total
                term.backward()
                loss+=float(term.detach());hit+=int((val.detach().argmax(1).cpu().numpy()==y).sum())
            norm=float(nn.utils.clip_grad_norm_(list(pars.values()),1.,foreach=False))
            if not np.isfinite(loss+norm):raise ValueError((fold,it,loss,norm))
            opt.step()
            history.append([it,loss,hit/total,norm])
            if it==0 or (it+1)%25==0 or it+1==n:print('fold',fold,it+1,n,'loss acc grad',np.mean(history[-25:],axis=0)[1:].round(4),'elapsed',round(time.time()-tick,1))
            if (it+1)%50==0 or it+1==n:
                write(resume,dict(state=snapshot(model),opt=opt.state_dict(),step=it+1,fold=fold,history=history,rng=torch.get_rng_state(),mps=torch.mps.get_rng_state(),digest=key))
        write(target,dict(state=snapshot(model),fold=fold,digest=key,history=history,labels=ds.l.tolist(),train=np.unique(allids).tolist()))
if __name__=='__main__':run()
