from projection import *
from sklearn.feature_extraction.text import TfidfVectorizer
def link(p,l,txt):
 c=[list(l).index(w) for w in F]
 cand=np.flatnonzero((p[:,c].sum(1)>.4)&np.isin(p.argmax(1),c))
 if len(cand)<2:return np.array([],int),np.array([],int)
 x=txt[cand];mat=np.zeros((len(x),len(x)))
 for n,w in [(1,1.),(2,.5)]:
    try:q=TfidfVectorizer(ngram_range=(n,n),binary=True,strip_accents='unicode',stop_words='english').fit_transform(x)
    except ValueError:continue
    mat+=w*(q@q.T).toarray()
 np.fill_diagonal(mat,0.);u=mat.argmax(1);idx=np.arange(len(cand))
 legit=mat[idx,u]>=np.maximum(.14,1.4*np.partition(mat,-2,axis=1)[:,-2])
 j=idx[(u>idx)&(u[u]==idx)&legit&legit[u]]
 return cand[j],cand[u[j]]
def signal_mix(p,l,a,b,v):
    delta=np.zeros(len(p));delta[a]=.5*(v['relative'][a]-v['relative'][b]);delta[b]=-delta[a]
    duo=modify(p,l,F,np.c_[-delta/2,delta/2])
    half=v['levels4'].copy();half[a]=delta[a];half[b]=delta[b]
    hybrid=modify(p,l,F,np.c_[-half/2,half/2])
    c=[list(l).index(t) for t in F];q=p.copy()
    # Transition between 3.7/3.8 only, allow other authors to stay dominant.
    i=np.r_[a,b];j=np.r_[b,a]
    if len(i):
        m=p[:,c];diff=np.diff(np.log(m.clip(1e-14,1)),axis=1).ravel()
        res=(.5*diff[i]-.5*diff[j]+.65*delta[i]).clip(-5,5)
        live=abs(diff[i])<=2.5
        q[np.ix_(i[live],c)]=softmax(np.c_[-res,res][live]*.5,1)*m[i[live]].sum(1,keepdims=True)
    return dict(dual=duo,mixed=hybrid,pairrank=q)
def run():
 ds.init();rows=[];links=[]
 d=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 for name,p,g,l,ids,y,t,m in extdata():
    a,b=link(p,l,d.loc[ids].text.values)
    print(name,len(a),sum(t[a]==t[b]))
    for key,q in signal_mix(p,l,a,b,signals(ids)).items():
        for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
            before=fusion.blend_batch(p,hg);after=fusion.blend_batch(q,hg)
            for part,use in m.items():rows.append([name,key,st,part,*metrics(before[use],after[use],y[use],t[use])])
 r=save('retrieval',rows,'data key stage part '+met)
 print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 z0=signals(ds.ids)
 def test(tag,ix,b,z,base):
    u=[];w=[]
    for f in range(5):
        i=np.flatnonzero(ds.fold[ix]==f)
        a,c=link(base[i],ds.l,ds.txt[ix[i]])
        u.extend(i[a]);w.extend(i[c])
    return signal_mix(base,ds.l,np.array(u,int),np.array(w,int),{k:v[ix] for k,v in z0.items()})
 replay('link13',test,['dual','mixed','pairrank'])
if __name__=='__main__':run()
