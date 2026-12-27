from learning import *
import fusion
from pack import R,V
from crosscheck import pb
from compare11 import load,LABELS
from readers11 import module
import evidence11 as evidence
import sys
def measure(base,cand,y,groups):
    _,grp=np.unique(groups,return_inverse=True)
    n=len(set(grp));w=np.random.default_rng(11).multinomial(n,[1/n]*n,3000).astype(float)
    cnt=np.zeros((n,18));gain=np.zeros_like(cnt)
    old=(base.argmax(1)==y);new=(cand.argmax(1)==y)
    np.add.at(cnt,(grp,y),1);np.add.at(gain,(grp,y),new.astype(float)-old)
    den=w@cnt;valid=(den.min(1)>0)
    ci=np.percentile((w[valid]@gain/den[valid]).mean(1)*100,[2.5,97.5])
    return [score(y,base),score(y,cand),100*(score(y,cand)-score(y,base)),*ci,(~old&new).sum(),(old&~new).sum()]
def both():
 s.setup();folder=P/'paired-check-v1';cols=pb()
 g=np.load(folder/'GLM_real.npz');f=np.load(folder/'flash_real.npz')
 online=np.load(folder/'joint.npz')
 fn=module(next(P.glob('data/*-code/pbfeat.py')))
 ind,actual=evidence.mkpairs(fn,P/'language',np.arange(len(g['ids'])),pd.Index(g['ids']).get_indexer(f['ids']),g['token'],f['raw'],LABELS)
 on=pd.Index(g['ids'][ind]).get_indexer(online['ids']);assert min(on)>=0
 assert np.allclose(actual[on],online['z'],atol=.002)
 recomputed=[]
 for j in ind:
    h=np.where(f['ids']==g['ids'][j])[0].item()
    v=f['raw'][h];u=g['token'][j]
    v=v[:evidence.span(v)];u=u[:evidence.span(u)]
    assert len(v)==len(u)
    a=fn.features(v,u,1,512)
    recomputed.append([a[fn.NAMES.index(n)] for n in cols.columns])
 frame=pd.DataFrame(recomputed,columns=cols.columns,index=g['ids'][ind])
 overlap=cols.index.intersection(frame.index)
 dev=(frame.loc[overlap]-cols.loc[overlap])/cols.std().clip(.001)
 pd.DataFrame(dict(mae=dev.abs().mean(),bias=dev.mean(),correlation=frame.loc[overlap].corrwith(cols.loc[overlap]))).to_csv(O/'feature_errors.csv')
 print('rows',len(frame),'train',len(overlap),'stdMAE',dev.abs().mean().mean(),'max logit diff',abs(actual[on]-online['z']).max())
 output=np.zeros((len(s.y),18));live=s.data.id.isin(overlap).to_numpy()
 for i,(t,v) in enumerate(s.split):
    h=fit(cols.values[t],s.y[t],.05)
    val=v[live[v]]
    output[val]=apply(h,frame.loc[s.data.id.iloc[val]].values)
 np.savez(P/'live_pair_oof.npz',ids=s.data.id.to_numpy(str),z=output,live=live,labels=s.labels.astype(str),fold=s.fold)
 allref=np.load(P/'likelihood.npz')
 table=[]
 for key in ('A','old','calD','27Bproxy','R07','six'):
    p=allref[key];ix=fusion.queue(p,s.labels);ok=ix[live[ix]]
    for name,q in [('table',allref['joint']),('real',output)]:
        for alpha in [.5,.75,1]:
            r=fusion.specialist(p,s.labels,ok,q[ok],alpha)
            table.append([key,name,alpha,len(ix),len(ok),*measure(p,r,s.y,s.groups),*[100*(score(s.y[v],r[v])-score(s.y[v],p[v])) for t,v in s.split]])
    np.savez(P/('live-'+key+'.npz'),ids=s.data.id.to_numpy(str),p=fusion.specialist(p,s.labels,ok,output[ok],.75),true=s.y,labels=s.labels.astype(str),fold=s.fold)
 names='BA0 BA gain lo95 hi95 fixed hurt'.split()
 table=pd.DataFrame(table,columns=['base','kind','weight','requested','scored',*names,'fold0','fold1','fold2','fold3','fold4'])
 table.to_csv(O/'actual.csv',index=False)
 print(table[(table['kind']=='real')&(table['weight']==.75)].iloc[:,:12].round(4).to_string(index=False))
 d,m=load();y=d['y']
 inds=pd.Index(g['ids'][ind]).get_indexer(d['ids'])
 x=np.stack([m[n] for n in ['native','Q','N']])
 res=[]
 for temp in [1,1.35,1.7]:
    p=softmax((x[0]*.65+x[1]*.25+x[2]*.30)/temp,1)
    a=fusion.queue(p,LABELS);ok=a[inds[a]>=0]
    for rate in [0,.5,.75,1.]:
        q=fusion.specialist(p,LABELS,ok,actual[inds[ok]],rate)
        res.append([temp,rate,len(a),len(ok),*measure(d['p'],q,y,d['g'])])
 df=pd.DataFrame(res,columns=['T','weight','candidates','scored',*names])
 print(df.round(3).to_string(index=False));df.to_csv(O/'external_live.csv',index=False)
def kimi():
 d,m=load();y=d['y'];k=LABELS.index('kimi-k3')
 a=np.load(P/'kimi-trial-v1/K.npz')
 ix=pd.Index(d['ids']).get_indexer(a['ids']);assert min(ix)>=0
 print('Kimi',a['elapsed'],a['peak'],len(ix),np.sum(y[ix]==k))
 rows=[]
 for key,p in [('Q',softmax(m['Q']/2.7,1)),('V10',d['p']),('V11',softmax((.65*m['native']+.25*m['Q']+.30*m['N'])/1.35,1))]:
    for w in [0,.05,.1,.2]:
        q=p.copy()
        for j,r in enumerate(ix):
            cols=[k]+[v for v in np.argsort(-p[r]) if v!=k][:2]
            q[r,cols]=softmax(log(q[r,cols])+a['z'][j,cols]*w)*q[r,cols].sum()
        rows.append([key,w,*measure(p,q,y,d['g'])])
 df=pd.DataFrame(rows,columns='base weight BA0 BA gain lo95 hi95 fixed hurt'.split())
 print(df.round(3));df.to_csv(O/'kimi_real.csv',index=False)
if __name__=='__main__':
 if sys.argv[1]=='kimi':kimi()
 else:both()
