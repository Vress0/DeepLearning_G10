from retrieval import *
def stacked(p,l,g,txt,v,fold):
    group=corrected(p,l,v,g,'group')
    q=group.copy();duo=group.copy();old=p.copy()
    for f in np.unique(fold):
        idx=np.flatnonzero(fold==f)
        a,b=link(p[idx],l,txt[idx]);q0=signal_mix(p[idx],l,a,b,dict(relative=v[idx],levels4=v[idx]))['pairrank']
        old[idx]=q0
        rows=idx[np.r_[a,b]];q[rows]=old[rows]
        valid=(g[idx[a]]>=0)&(g[idx[a]]==g[idx[b]])
        rows=idx[np.r_[a[valid],b[valid]]];duo[rows]=old[rows]
    return dict(independent=old,group=group,combined=q,confirmed=duo)
def gpt(p,l,g,signals):
    c=[list(l).index(w) for w in T]
    chosen=np.isin(p.argmax(1),c)&(p[:,c].sum(1)>.45)&(g>=0);idx=np.flatnonzero(g>=0)
    out={}
    for k,v in signals.items():
        delta=np.zeros_like(v)
        if len(idx):
            totals=np.zeros((g.max()+1,3));np.add.at(totals,g[idx],v[idx])
            mean=totals/np.bincount(g[idx]).clip(1)[:,None]
            delta[chosen]=v[chosen]-mean[g[chosen]]
        out[k]=modify(p,l,T,delta)
    return out
def run(name):
 ds.init();d=np.load(P/'triad-fit.npz') if name=='triad' else np.load(P/'depth-fit.npz')
 def classify(p,g,l,ids,txt,fold):
    ix=pd.Index(d['ids']).get_indexer(ids);assert ix.min()>=0
    if name=='triad':return gpt(p,l,g,{tag:d[tag][ix] for tag in ['levels','trend']})
    return stacked(p,l,g,txt,d['pairlevels'][ix],fold)
 rows=[];record={};overlap=[]
 ext=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 for tag,p,g,l,ids,y,t,m in extdata():
    methods=classify(p,g,l,ids,ext.loc[ids].text.values,np.zeros(len(p)))
    for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
        before=fusion.blend_batch(p,hg);saves={}
        for key,q in methods.items():
            after=fusion.blend_batch(q,hg)
            record[tag+key+st]=after
            for part,use in m.items():rows.append([tag,key,st,part,*metrics(before[use],after[use],y[use],t[use])])
            saves[key]=set(np.flatnonzero((after.argmax(1)==y)&(before.argmax(1)!=y)))
        for a,b in itertools.combinations(saves,2):
            overlap.append([tag,st,a,b,len(saves[a]&saves[b]),len(saves[a]|saves[b])])
 save(name+'-overlap',overlap,'data stage a b intersection union')
 np.savez_compressed(P/(name+'-compare.npz'),**record)
 r=save(name+'-compare',rows,'data key stage part '+met);print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 def test(tag,ix,b,z,base,g):return classify(base,g,ds.l,ds.ids[ix],ds.txt[ix],ds.fold[ix])
 replay(name+'13',test,list(methods),True)
if __name__=='__main__':
 import sys
 run(sys.argv[1])
