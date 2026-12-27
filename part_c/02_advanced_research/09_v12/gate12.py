from baseline import *
from learning import fit,apply,weights,center,GroupKFold,groups
from verification import measure
import crosscheck
import evidence11
def inner(k):
    crosscheck.P=OLD
    d=np.load(OLD/f'folds0/fits{k}.npz')
    t,v=s.split[k];assert np.array_equal(t,d['t']) and np.array_equal(v,d['v'])
    z=d['A'][:,:4];w=weights(z,s.y[t]);p=softmax(np.einsum('nic,i->nc',z,w),1)
    x=crosscheck.pb().values;gl=np.zeros_like(p)
    for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
        gl[b]=apply(fit(x[t[a]],s.y[t[a]],.05),x[t[b]])
    return t,v,p,gl
def qmask(p,mode):
    c=fusion.glm_cols(s.labels)
    a=p[:,c]
    if mode=='full':return np.ones(len(p),bool)
    if mode=='base':return np.isin(np.arange(len(p)),fusion.queue(p,s.labels))
    mass,sec,peak={'wide':(.08,.005,.985),'tight':(.32,.025,.91),'same':(.18,.017,.95)}[mode]
    return (a.sum(1)>=mass)&(a.max(1)<peak)&(np.sort(a,1)[:,-2]>sec)
def action(p,z,mask,threshold=0,weight=.75):
    c=fusion.glm_cols(s.labels);a=z[:,c]
    signal=np.sort(a,1)[:,-1]-np.sort(a,1)[:,-2]
    return fusion.specialist(p,s.labels,np.flatnonzero(mask&(signal>=threshold)),z[mask&(signal>=threshold)],weight)
def table():
    p,q,r,actual=init()
    y=s.y;c=fusion.glm_cols(s.labels)
    with np.load(OLD/'likelihood.npz') as m:public=m['joint']
    params=[];inners=[];outs={};timing={};profiles=[]
    for k in range(5):
        t,v,pr,gl=inner(k)
        base=qmask(pr,'base');truth=y[t]
        a=action(pr,gl,base);allq=action(pr,gl,np.ones(len(pr),bool))
        h=np.sort(gl[:,c],1);weak=(h[:,-1]-h[:,-2])<.5
        old=pr.argmax(1);new=a.argmax(1);miss=~base&(old!=truth)&np.isin(old,c)&np.isin(truth,c)
        inners.append([k,len(t),base.sum(),sum(base&weak),sum(weak&(old==truth)&(new!=truth)),sum(weak&(old!=truth)&(new==truth)),sum(miss),sum(miss&(allq.argmax(1)==truth)),sum(~base&(old!=truth)&(allq.argmax(1)==truth)),sum(~base&(old==truth)&(allq.argmax(1)!=truth))])
        for stage,modes,cuts,ws in [('control',['base'],[0],[.75]),('only_queue',['tight','base','wide','same'],[0],[.75]),('only_accept',['base'],[0,.25,.5,1.0],[.5,.75,1.]),('joint',['tight','base','wide','same'],[0,.25,.5,1.0],[.5,.75,1.]),('all',['full'],[0],[.75]),('wide',['wide'],[0],[.75]),('equal',['same'],[0],[.75])]:
            choices=[]
            for mode in modes:
                mask=qmask(pr,mode)
                for thresh in cuts:
                    for w in ws:
                        b=action(pr,gl,mask,thresh,w)
                        choices.append((score(truth,b)-.0003*mask.mean()-.00001*(thresh+abs(w-.75)),mode,thresh,w))
            _,mode,threshold,w=max(choices);params.append([stage,k,mode,threshold,w])
            take=qmask(p[v],mode)
            timing[stage]=timing.get(stage,0)+int(take.sum())
            for kind,z in [('table',public),('live',actual)]:
                if kind=='live' and mode not in ['base','tight']:continue
                out=outs.setdefault(kind+'_'+stage,p.copy())
                out[v]=action(p[v],z[v],take,threshold,w)
        err=np.where(old!=truth)[0]
        for j in range(18):
            for l in range(j+1,18):
                n=((old==j)&(truth==l)).sum();m=((old==l)&(truth==j)).sum()
                cost=100/18*(n/(truth==l).sum()+m/(truth==j).sum())
                profiles.append([k,s.labels[j],s.labels[l],m,n,cost])
    prof=pd.DataFrame(profiles,columns='fold left right LR RL upper_pp'.split())
    prof.to_csv(O/'inner_pairs.csv',index=False)
    print(prof.groupby(['left','right']).upper_pp.mean().nlargest(5))
    pd.DataFrame(params,columns='mode fold queue threshold weight'.split()).to_csv(O/'policy.csv',index=False)
    pd.DataFrame(inners,columns='fold n queued weak weak_hurt weak_fixed missed_pair recoverable_pair new_fixed new_hurt'.split()).to_csv(O/'inner.csv',index=False)
    assert np.allclose(outs['live_control'],r)
    # No mixing incomplete live-fold comparisons with fully measured ones.
    outs={k:v for k,v in outs.items() if k.startswith('table_') or k in ('live_control','live_only_accept')}
    estimates=[];cost=(867.205+738.359)/1022/60
    for key,b in outs.items():
        signal,tag=key.split('_',1);base=outs[signal+'_control'];minutes=(timing[tag]-timing['control'])*cost
        m=measure(base,b,y,s.groups)
        estimates.append([key,timing[tag],*m,minutes,m[2]/minutes if minutes>0 else np.nan])
    df=pd.DataFrame(estimates,columns='method requests base BA delta lo hi fixed hurt extra_est_min pp_per_added_min'.split())
    df.to_csv(O/'gate.csv',index=False);print(df.round(4).to_string(index=False))
    np.savez(P/'gate.npz',ids=s.data.id.to_numpy(str),fold=s.fold,labels=s.labels.astype(str),**outs)
def token_test():
    root=OLD/'paired-check-v1'
    u=np.load(root/'GLM_real.npz');f=np.load(root/'flash_real.npz')
    matches=pd.Index(f['ids']).get_indexer(u['ids']);assert min(matches)>=0
    rows=[]
    for j,i in enumerate(matches):
        a=u['token'][j];b=f['raw'][i]
        size=evidence11.span(a);assert size==evidence11.span(b)
        diff=a[:size,0].astype(float)-b[:size,0]
        clipped=diff.clip(-3.,3.)
        rows.append([u['ids'][j],size,diff.sum(),diff.mean(),np.sqrt(size)*diff.mean(),np.sqrt(size)*clipped.mean(),clipped[:64].mean(),clipped[64:].mean() if size>64 else np.nan])
    stats=pd.DataFrame(rows,columns='id tokens total mean root capped early late'.split()).set_index('id')
    stats.to_csv(P/'token-contrast.csv')
    idx=pd.Index(s.data.id).get_indexer(stats.index);mask=idx>=0
    view=stats.iloc[mask].copy();view['model']=s.labels[s.y[idx[mask]]]
    view['agree']=np.where(view.late.isna(),np.nan,np.sign(view.early)==np.sign(view.late))
    view.groupby('model').agg({'tokens':['size','mean'],'total':'mean','mean':'mean','root':'mean','capped':'mean','agree':'mean'}).to_csv(O/'token.csv')
    from sklearn.metrics import roc_auc_score
    sub=view[view.model.isin(['glm-5.3','glm-5.3-flash'])]
    print('token AUROC conditional on active rows',[(k,round(roc_auc_score(sub.dropna(subset=[k]).model=='glm-5.3',sub.dropna(subset=[k])[k]),4)) for k in stats.columns[1:]])
if __name__=='__main__':table();token_test()
