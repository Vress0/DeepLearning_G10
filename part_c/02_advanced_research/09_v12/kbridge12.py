"""Measure portability of Kimi-vs-neutral likelihood. Use document-level summaries across tokenizers."""
from livepb import *
from kimi_run12 import select,selection
from ref4 import loadtext
from subsets12 import rows,metrics
from stress_extra import restore
from sklearn.metrics import roc_auc_score
D=['lp_mean','fdg','bpc','surprise_mean','top1','ent_mean']
FIELDS='lp_mean lp_std lp_q10 lp_q25 lp_q50 lp_q75 lp_q90 ent_mean ent_std fdg surprise_mean z_mean top1 lp_mean_first lp_mean_second bpc tok_per_char'.split()
def extract(f,txt):
    z=np.load(f);fn=module(next(OLD.glob('data/*-code/pbfeat.py')))
    feats=[]
    for i,t in zip(z['ids'],z['token']):
        a=t[:evidence11.span(t)].astype('d').copy()
        assert len(a) and np.isin(a[:,3],[0,1]).all()
        a[:,3]=1-a[:,3]
        feats.append(fn.one(a,len(txt[i])))
    return pd.DataFrame(feats,index=z['ids'])
def design(k,r):
    x=np.column_stack([k[FIELDS].values,(k[D]-r.loc[k.index,D]).values]);assert np.isfinite(x).all()
    return x
def load():
    s.setup()
    txt=loadtext()
    k=pd.read_parquet(P/'assets/ntl-e11b-audit-oofs/kimi_q2_train_2699.parquet').set_index('id').loc[s.data.id]
    r=extract(P/'ref4.npz',txt)
    return k,r,txt
def add(p,c,logit,w=.7):
    q=log(p);q[:,c]+=w*np.clip(logit,-6.5,6.5)
    return softmax(q,1)
def study():
    k,r,txt=load();x=design(k,r)
    c=list(s.labels).index('kimi-k3');y=(s.y==c).astype(int)
    pred=np.zeros(len(y))
    for t,v in s.split:
        pred[v]=apply(fit(x[t],y[t],.22),x[v]).ravel()+np.log(17)
    assert np.isfinite(pred).all()
    print('OOF AUC',roc_auc_score(y,pred))
    np.savez(P/'q4contrast.npz',**fit(x,y,.22),ids=k.index.to_numpy(str),oof=pred,labels=s.labels.astype(str),features=FIELDS+[f'd_{d}' for d in D])
    rows=[]
    for key in ['calD','six','e11','27Bproxy','native']:
        p=np.load(P/'hybrids.npz')[key+'A'];q=p.copy()
        mask=select(p,s.labels)
        q[mask]=add(p[mask],c,pred[mask])
        rows.append([key,mask.sum(),*measure(p,q,s.y,s.groups)])
    df=pd.DataFrame(rows,columns='key eligible BA0 BA delta lo hi fixed hurt'.split())
    print(df.round(4).to_string(index=False));df.to_csv(O/'contrast.csv',index=False)
def validate():
    k,r,txt=load();m=np.load(P/'q4contrast.npz');src=P/'audit-kimi-v1/signals.npz'
    ix=extract(src,txt)
    anchor=ix.index.intersection(k.index)
    assert len(anchor)>=80 and set(selection()[1])<=set(ix.index)
    # No target label enters the correction. Compare against Q2 on overlapping train documents.
    x=design(ix,r);x2=design(k.loc[anchor],r);x3=design(ix.loc[anchor],r)
    shift=(x3-x2).mean(0)
    raw=apply(m,x).ravel()+np.log(17);adj=apply(m,x-shift).ravel()+np.log(17)
    analysis=pd.DataFrame(dict(name=m['features'],mean_shift=shift,shift_sd=shift/m['sd'],LLR_offset=m['w'][0]*shift/m['sd'],corr=[np.corrcoef(u,v)[0,1] for u,v in zip(x2.T,x3.T)]))
    analysis.to_csv(O/'kshift.csv',index=False)
    print('anchors',len(anchor),'total LLR offset',float((raw-adj).mean()),'LLR correlation',np.corrcoef(apply(m,x2).ravel(),apply(m,x3).ravel())[0,1])
    logits=pd.DataFrame(dict(direct=raw,adjusted=adj),index=ix.index)
    a,frame,y,parts=rows();pre=np.load(P/'stress_extra.npz')
    assert np.all(pre['ids']==frame.index)
    e=np.load(P/'external11.npz');base=np.load(P/'hybrids.npz')['externalA'];initial=restore(base,e['clusters'])
    info=[];save={}
    for name,b,p,ids,labs,g,truth,group,subsets in [('scale',a['after'],pre['pre'],pre['ids'],a['labels'],a['clusters'],y,frame.ancestry_group_id.to_numpy(),parts),('dev',base,base,e['ids'],e['labels'],e['clusters'],e['y'],e['groups'],dict(all=np.ones(len(base),bool)))]:
        use=select(p,labs);c=list(labs).index('kimi-k3')
        assert np.isfinite(logits.reindex(ids[use]).values).all()
        save[name+'ids']=ids;save[name+'labels']=labs
        for mode in logits:
            u=logits.loc[ids[use],mode].values
            pred=(p if name=='scale' else initial).copy()
            pred[use]=add(pred[use],c,u);q=fusion.blend_batch(pred,g)
            save[name+mode]=q
            for part,mask in subsets.items():
                if part=='development':continue
                info.append([name,part,mode,(use&mask).sum(),(use&mask&(truth==c)).sum(),*metrics(b[mask],q[mask],truth[mask],group[mask])])
    np.savez_compressed(P/'k-validation.npz',**save,anchor=anchor.to_numpy(str),shift=shift,raw=raw,adj=adj,ids=ix.index.to_numpy(str))
    df=pd.DataFrame(info,columns='data part mode read actual_k n prompts classes base BA delta lo hi draws fixed hurt'.split());df.to_csv(O/'k-validation.csv',index=False);print(df.round(4).to_string(index=False))
if __name__=='__main__':
 import sys
 if len(sys.argv)>1:validate()
 else:study()
