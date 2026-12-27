"""Separate upstream initialization, preserving the original fold definitions and training recipe."""
from lora_fit13 import *
import lora_fit13 as fit
import lora_eval13 as evaluate
from common13 import pd,O
import sys
target=P/'upstream13'
def sources():
    ds.init();df=pd.read_parquet(P/'pretrain.parquet')
    keys=[hashlib.sha256(t.encode()).digest() for t in df.text]
    groups=[]
    for _,ids in df.groupby('prompt_group',sort=True).indices.items():groups.extend(partition(ids,keys))
    assert sorted(np.concatenate(groups))==list(range(len(df)))
    return df,groups
def pretrain():
    df,groups=sources()
    dest=target/'init.pt';resume=target/'progress.pt'
    if dest.exists():return
    fit.root=target
    truth=df.model.map(list(ds.l).index).values
    counts=np.bincount(truth)
    wt=np.sqrt(counts.mean()/counts);wt/=wt[truth].mean()
    index=np.load(target/'train/index.npz')
    identity=hashlib.sha256((sha(P/'pretrain.parquet')+sha(Path(__file__))+sha(Path('lora_fit13.py'))+str(index['digest'])).encode()).hexdigest()
    torch.manual_seed(SEED);model=Reader().train()
    pars=live(model)
    opt=torch.optim.AdamW([dict(params=[v for k,v in pars.items() if not k.startswith('head')]),dict(params=list(model.head.parameters()))],lr=.0002,weight_decay=.01,foreach=False)
    scheduled=[];acc=[];count=0
    for batch in batches(index['index'],SEED):
        count+=sum(int(z[2]) for z in batch);acc.append(batch)
        if count>=28:scheduled.append((acc,count));acc=[];count=0
    if acc:scheduled.append((acc,count))
    assert sum(n for _,n in scheduled)==len(truth)
    n=len(scheduled);start=0;history=[]
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True);assert ck['digest']==identity
        restore(model,ck['state']);opt.load_state_dict(ck['opt']);start=ck['step'];history=ck['history']
        torch.set_rng_state(ck['rng']);torch.mps.set_rng_state(ck['mps'])
    weights=torch.tensor(wt,dtype=torch.float32,device='mps')
    tick=time.time()
    for it in range(start,n):
        batchset,total=scheduled[it]
        factor=min(1,(it+1)/max(1,.08*n))*(.15+.85*.5*(1+math.cos(math.pi*it/n)))
        for group,lr in zip(opt.param_groups,[.00018,.0007]):group['lr']=lr*factor
        opt.zero_grad(set_to_none=True);loss=0.;hit=0
        for batch in batchset:
            x,lens,meta=data(batch);y=truth[meta[:,1]]
            val=model(x,lens,meta)
            term=F.cross_entropy(val,torch.tensor(y,device='mps',dtype=torch.long),weight=weights,label_smoothing=.04,reduction='sum')/total
            term.backward();loss+=float(term.detach());hit+=int((val.detach().argmax(1).cpu().numpy()==y).sum())
        norm=float(nn.utils.clip_grad_norm_(list(pars.values()),1.,foreach=False))
        if not np.isfinite(norm+loss):raise ValueError((it,loss,norm))
        opt.step();history.append([it,loss,hit/total,norm])
        if it==0 or (it+1)%25==0 or it+1==n:print('pretrain',it+1,n,np.mean(history[-25:],axis=0)[1:].round(4),round(time.time()-tick,1))
        if (it+1)%50==0 or it+1==n:
            write(resume,dict(state=snapshot(model),opt=opt.state_dict(),step=it+1,history=history,rng=torch.get_rng_state(),mps=torch.mps.get_rng_state(),digest=identity))
    write(dest,dict(state=snapshot(model),digest=identity,history=history,labels=ds.l.tolist()))
if __name__=='__main__':
    target.mkdir(exist_ok=True);action=sys.argv[1]
    if action=='encode':
        df,groups=sources();encode(groups,df.text.values,target/'train')
    elif action=='pretrain':pretrain()
    elif action=='adapt':fit.run(target/'init.pt')
    elif action=='evaluate':
        evaluate.root=target
        if not (O/'adapt13cv_paired.csv').exists():evaluate.main('adapt13cv')
        if not (O/'adapt-external.csv').exists():evaluate.outside('adapt-external')
    else:raise SystemExit(2)
