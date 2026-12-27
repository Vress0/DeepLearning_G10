from common13 import *
from experts12 import hybrid
from kimi_run12 import select
import fusion
from scipy.special import softmax
def init():
 global y,l,g,fold,ids,proxies,ll,z,ref,heads,groups,txt
 ref=old('reference');y=ref['y'];l=ref['labels'];g=ref['group'];fold=ref['fold'];ids=ref['ids']
 tr=pd.read_csv(D/'assets/name-that-llm/train.csv',dtype=str,keep_default_na=False).set_index('id').loc[ids]
 assert np.array_equal(l[y],tr.model)
 txt=tr.text.values;groups=tr.prompt_id.values
 assert pd.Series(fold,index=groups).groupby(level=0).nunique().max()==1
 z=old('q4contrast')['oof'];db=old('livepb');ll=pd.DataFrame(db['ll'],index=db['ids'],columns=db['labels']).reindex(ids).values
 v=old('hybrids');assert np.array_equal(v['ids'],ids)
 d=np.load(OLD/'likelihood.npz');n=old('assets/ntl-e11b-audit-oofs/e11b_component_oofs_2699')
 ix=pd.Index(n['ids']).get_indexer(ids);assert ix.min()>=0 and (n['labels'][n['y'][ix]]==l[y]).all()
 mat=n['native_q8_plain'][ix][:,[list(n['labels']).index(k) for k in l]]
 heads={'native':mat,'27Bproxy':d['27Bproxy'],'N':np.load(OLD/'newpool.npz')['probs']}
 strong=softmax((.65*mat+.25*np.log(heads['27Bproxy'].clip(1e-14))+.30*np.log(heads['N'].clip(1e-14)))/1.35,1)
 proxies={}
 for tag,raw in [('calD',ref['p']),('e11',strong)]:
    sel=np.isin(np.arange(len(y)),fusion.queue(raw,l))&np.isfinite(ll[:,0])
    proxies[tag]=raw,v[tag],sel
def pb(tag,ix):
 raw,base,sel=proxies[tag];p=base[ix].copy()
 for fid in np.unique(fold[ix]):
    t=np.flatnonzero(fold[ix]==fid);u=np.flatnonzero(sel[ix[t]]);a=t[u]
    p[a]=hybrid(raw[ix[t]],l,u,ll[ix[a]])[u]
 return p
def kapply(p,l,z,wide=False,alternate=False):
 c=list(l).index('kimi-k3')
 m=select(p,l) if not wide else (np.argsort(-p,1)[:,:5]==c).any(1)&(p[:,c]>.025)&(p.max(1)<.98)
 u=np.flatnonzero(m)
 u=u[np.argsort(-p[u,c]*(1-p[u,c]),kind='stable')][:500]
 assert np.isfinite(z[u]).all()
 a=np.log(p[u].clip(1e-30));v=z[u].clip(-6.5,6.5)
 if alternate:
    # GPT-5.5 is the primary competing model. Require stronger support for small positive updates there.
    v=np.where((p[u].argmax(1)==list(l).index('gpt-5.5'))&(v>0)&(v<1),0,v)
    v=np.where((p[u].argmax(1)==c)&(v<0),v*.65,v)
 a[:,c]+=.70*v;q=p.copy();q[u]=softmax(a,1);return q
def focus(p,q,l,y):
 for tag,classes in [('Gemini',['gemini-3.7-flash','gemini-3.8-flash']),('SolTerra',['gpt-5.6-sol','gpt-5.6-terra']),('Triad',['gpt-5.6-sol','gpt-5.6-terra','gpt-5.6-luna'])]:
    c=[list(l).index(k) for k in classes];order=np.argsort(-p,1);a=order[:,0];b=q.argmax(1)
    sub=np.isin(y,c);pair=np.isin(b,c);sw=sub&pair&(y!=b)
    rank=np.argsort(order,1)[np.arange(len(y)),y]+1
    take=np.isin(order[:,:2],c).all(1)&(np.sort(p,1)[:,-2]>=.05)
    gap=np.sort(p,1)[:,-1]-np.sort(p,1)[:,-2]
    reachable=sw&(rank<=2)&take
    weight=100/(18*np.bincount(y)[y])
    yield tag,dict(total=sub.sum(),top2=sum(sub&(rank<=2)),top3=sum(sub&(rank<=3)),swaps=sw.sum(),swap2=sum(sw&(rank<=2)),swap3=sum(sw&(rank<=3)),missed=sum(sw&~take),gate=sum(take),gate_others=sum(take&~sub),reachable=sum(reachable),close=sum(reachable&(gap<.25)),swap_pp=weight[sw].sum(),reachable_pp=weight[reachable].sum(),other_intrusions=sum(~sub&pair),post_hurt=sum(sub&(a==y)&(b!=y)),post_swap=sum(sw&(a==y)),post_fix=sum(sub&(a!=y)&(b==y)),margin_sum=gap[sw].sum())
def run():
 init();v=old('hybrids');rows=[];cases=[];risk=[];cov=[]
 base=ref['p'];m=ref['glm'];b=v['calDA'];a=ref['a'];post=fusion.blend_batch(b,g)
 wrong=(base.argmax(1)==y)&(m.argmax(1)!=y);fix=(base.argmax(1)!=y)&(m.argmax(1)==y)
 for tag,p,q in [('global',m,b),('global_paired',a,post),('fold',m,pb('calD',np.arange(len(y)))),('fold_paired',a,fusion.blend_batch(pb('calD',np.arange(len(y))),g))]:
    gain=(q.argmax(1)==y)&(p.argmax(1)!=y);hurt=(q.argmax(1)!=y)&(p.argmax(1)==y)
    rows.append([tag,*metrics(p,q,y,groups),sum(gain&wrong),sum(gain&~wrong),sum(hurt&fix),sum(hurt&~fix),sum(wrong&(q.argmax(1)==y)),sum(fix&(q.argmax(1)!=y))])
 print(save('pb-flow',rows,'calibration '+met+' recovery new_gain lost new_harm recovered_state lost_state').round(4).to_string(index=False))
 for path in sorted((D/'kpanels').glob('*.npz')):
    t=np.load(path);ix=t['ix'];mode=path.stem.rstrip('0123456789')
    r=pb('calD',ix);x=kapply(r,l,z[ix]);q=fusion.blend_batch(x,t['group'])
    assert np.array_equal(q.argmax(1),t['pred'][:,list(t['names']).index('calDK')])
    for vers,before,after in [('V11',m[ix],fusion.blend_batch(m[ix],t['group'])),('V12',x,q)]:
        for tag,e in focus(before,after,l,y[ix]):cases.append(dict(version=vers,mode=mode,family=tag,**e))
        if path.stem=='full0':
            rows=pd.DataFrame(dict(id=ids[ix],truth=l[y[ix]],before=l[before.argmax(1)],after=l[after.argmax(1)],truth_rank=(-before).argsort(1).argsort(1)[np.arange(len(ix)),y[ix]]+1,gap=-np.diff(np.sort(-before,axis=1)[:,:2]).ravel()*-1))
            rows.to_csv(P/(vers+'-family.csv'),index=False)
            np.savez(P/(vers+'-full.npz'),ids=ids[ix],pre=before,post=after,y=y[ix],labels=l)
 agg=pd.DataFrame(cases).groupby(['version','mode','family']).mean().reset_index()
 agg['mean_margin']=agg.pop('margin_sum')/agg.swaps
 agg.to_csv(O/'opportunity.csv',index=False)
 print(agg.query('mode=="full"').round(4).to_string(index=False))
 ex=old('external11')
 for name,labels,truth,head in [('proxy',l,y,heads),('dev',ex['labels'],ex['y'],{t:ex[t] for t in ['native','Q','N']})]:
    for tag,cc in [('Flash',['gemini-3.7-flash','gemini-3.8-flash']),('GPT',['gpt-5.6-sol','gpt-5.6-terra','gpt-5.6-luna'])]:
        sub=np.isin(labels[truth],cc)
        for rank in [2,3]:
            hit=np.array([((np.argsort(-x,1)[:,:rank]==truth[:,None]).any(1)&sub) for x in head.values()])
            cov.append([name,tag,rank,sub.sum(),*hit.sum(1),hit.any(0).sum(),sum(~hit[0]&hit[1]),sum(~hit[0]&hit[2])])
 print(save('coverage',cov,'set family rank total native Q N union Q_rescues N_rescues'))
if __name__=='__main__':run()
