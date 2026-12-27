"""Joint hypotheses evaluated only where the original Flash context applies."""
from union import *
def run():
 ds.init();d=np.load(P/'depth-fit.npz')
 def classify(p,g,l,ids,txt,fold,target):
    i=pd.Index(d['ids']).get_indexer(ids);assert i.min()>=0
    v=d['pairlevels'][i];s=inputs(target,ids)[:,0]
    def pred(a):return stacked(p,l,g,txt,a,fold)['confirmed']
    # Same pair eligibility for all methods. The syntactic axis was fit on the same pairs.
    return dict(axis=pred(v),syntax=pred(s),equal=pred((s+v)*.5),augmented=pred(v+.5*s))
 ext=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 rows=[];overlap=[];record={}
 for tag,p,g,l,ids,y,t,m in extdata():
    methods=classify(p,g,l,ids,ext.loc[ids].text.values,np.zeros(len(p)),'external')
    for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
        before=fusion.blend_batch(p,hg);saves={}
        for key,v in methods.items():
            after=fusion.blend_batch(v,hg);record[tag+key+st]=after
            for part,use in m.items():rows.append([tag,key,st,part,*metrics(before[use],after[use],y[use],t[use])])
            saves[key]=set(np.flatnonzero((after.argmax(1)==y)&(before.argmax(1)!=y)))
        for a,b in itertools.combinations(saves,2):overlap.append([tag,st,a,b,len(saves[a]&saves[b]),len(saves[a]|saves[b])])
 save('synergy-overlap',overlap,'data stage a b intersection union')
 r=save('synergy',rows,'data key stage part '+met);print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 np.savez_compressed(P/'synergy-compare.npz',**record)
 def test(tag,ix,b,z,base,g):return classify(base,g,ds.l,ds.ids[ix],ds.txt[ix],ds.fold[ix],'official')
 replay('synergy13',test,list(methods),True)
if __name__=='__main__':run()
