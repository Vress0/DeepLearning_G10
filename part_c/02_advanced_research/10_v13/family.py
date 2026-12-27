from local_style import *
from panels import replay
from sklearn.feature_extraction.text import TfidfVectorizer
from common13 import restore
def align(z,ids,key,mode):
 i=pd.Index(z[key+'_ids']).get_indexer(ids);assert i.min()>=0
 return z[key+'_'+mode][i]
def peers(texts,q,pred,l,sig):
    # Independent implementation of the recent public reciprocal Flash conflict hypothesis
    c=[list(l).index(w) for w in F];out=pred.copy()
    idx=np.flatnonzero(np.isin(pred,c)&(pred==q.argmax(1))&(q[:,c].sum(1)>.4))
    if len(idx)<2:return out
    sim=np.zeros((len(idx),len(idx)))
    for k,w in [(1,1.),(2,.5)]:
        try:v=TfidfVectorizer(ngram_range=(k,k),stop_words='english',binary=True,strip_accents='unicode').fit_transform(texts[idx])
        except ValueError:continue
        sim+=w*(v@v.T).toarray()
    np.fill_diagonal(sim,0);a=np.arange(len(idx));j=sim.argmax(1)
    clean=(sim[a,j]>=np.maximum(.14,1.4*np.partition(sim,-2,axis=1)[:,-2]))
    take=clean&clean[j]&(j[j]==a)&(pred[idx]==pred[idx[j]])
    i,b=idx[take],idx[j[take]]
    logit=np.diff(np.log(q[:,c].clip(1e-20)),axis=1).ravel()
    u=np.diff(sig,axis=1).ravel()
    v=logit[i]-.85*logit[b]+.22*(u[i]-u[b])
    out[i]=np.where(abs(logit[i])<=.95,np.where(v>0,c[1],c[0]),pred[i])
    return out
def modify(p,l,classes,x):
    c=[list(l).index(i) for i in classes];mask=np.isin((-p).argsort(1)[:,:2],c).all(1)&(np.sort(p,1)[:,-2]>=.05)
    prob=p[mask][:,c];logp=np.log(prob.clip(1e-15));delta=x[mask,:len(c)].clip(-1.5,1.5)*.55
    q=p.copy();q[np.ix_(mask,c)]=softmax(logp+delta,1)*prob.sum(1,keepdims=True)
    return q
def run():
 ds.init();a,k,d,y,m=external()
 ex=old('external11');e=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[ex['ids']]
 dev=old('k-validation')['devdirect']
 data=[('scale','external',d.index,d.text.values,k['labels'],y,d.ancestry_group_id.values,k['post'],k['clusters']),('dev','external',e.index,e.text.values,ex['labels'],ex['y'],ex['groups'],restore(dev,ex['clusters']),ex['clusters'])]
 for v in ds.proxies:
    p=ds.pb(v,np.arange(len(ds.y)))
    data.append((v,'official',ds.ids,ds.txt,ds.l,ds.y,ds.groups,ds.kapply(p,ds.l,ds.z),ds.g))
 rows=[];preds={}
 for name,st,ids,txt,l,truth,groups,p,g in data:
    base=fusion.blend_batch(p,g);preds[name+'_ids']=np.array(ids,str)
    for family,cc in [('flash',F),('gpt',T)]:
        z=np.load(P/(family+'-head.npz'))
        for mode in ['stable','all']:
            sig=align(z,ids,st,mode)
            for subset in ([cc] if family=='flash' else [cc[:2],cc]):
                tag=family+str(len(subset))+'_'+mode
                q=modify(p,l,subset,sig);post=fusion.blend_batch(q,g)
                preds[name+tag]=post
                for stage,b,r in [('pre',p,q),('final',base,post)]:
                    rows.append([name,tag,stage,*metrics(b,r,truth,groups)])
            if family=='flash':
                # Never compare topics across validation folds.
                out=base.argmax(1)
                for idx in ([np.flatnonzero(ds.fold==f) for f in range(5)] if st=='official' else [np.arange(len(out))]):
                    out[idx]=peers(txt[idx],p[idx],out[idx],l,sig[idx])
                preds[name+'peer'+mode]=out
                rows.append([name,'peer'+mode,'final',*metrics(base,np.eye(18)[out],truth,groups)])
 np.savez_compressed(P/'family.npz',**preds)
 v=save('family',rows,'data method stage '+met)
 print(v[v.stage=='final'].pivot(index='method',columns='data',values='delta_pp').round(4))
if __name__=='__main__':run()
