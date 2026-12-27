"""Joint versus independent local changes on two fixed external batches. No parameters fitted."""
from union import *
from guard_infer13 import guarded
import guard_infer13
from scipy.special import log_softmax
from compare52 import cut
guard_infer13.np=np
guard_infer13.log_softmax=log_softmax
guard_infer13.softmax=softmax
def run():
 ds.init();d=np.load(P/'depth-fit.npz')
 b=np.load(P/'bc/g10-bc-out.npz')
 old_guard=np.load(P/'bc/group-scores.npz')
 old_syntax=np.load(P/'synergy-compare.npz')
 text=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 scores={};recs=[];overlap=[];slices=[];totals=[];classrows=[]
 start=0
 for tag,p,g,l,ids,y,t,m in extdata():
    rows=np.arange(start,start+len(p));start+=len(p);data=text.loc[ids]
    ix=pd.Index(d['ids']).get_indexer(ids);assert ix.min()>=0
    v=d['pairlevels'][ix]+.5*inputs('external',ids)[:,0]
    def syntax(q):return stacked(q,l,g,data.text.values,v,np.zeros(len(g)))['confirmed']
    records={key:{k:b[key+'_'+k] if k=='labels' else b[key+'_'+k][rows] for k in ['plain','center','multi','labels']} for key in ['q14','phi']}
    def guard(q):return guarded(q,l,records)
    s=syntax(p);r=guard(p)
    np.testing.assert_allclose(s,old_syntax[tag+'augmentedpre'],atol=1.e-7)
    np.testing.assert_allclose(r,old_guard[tag+'protectpre'],atol=1.e-7)
    methods=dict(base=p,syntax=s,guard=r,guard_syntax=syntax(r),syntax_guard=guard(s))
    for stage in ['pre','final']:
        cases={key:fusion.blend_batch(q,g) if stage=='final' else q for key,q in methods.items()}
        for key,pred in cases.items():
            assert np.allclose(pred[g<0],cases['base'][g<0],atol=1.e-7)
            scores[tag+'_'+key+'_'+stage]=pred
            assert np.allclose(pred.sum(1),1) and np.isfinite(pred).all()
        for left,right in [('base','guard_syntax'),('base','syntax_guard'),('guard','guard_syntax'),('guard','syntax_guard'),('guard_syntax','syntax_guard')]:
            for part,mask in m.items():recs.append([tag,stage,left,right,part,*metrics(cases[left][mask],cases[right][mask],y[mask],t[mask])])
            cut(slices,tag+'-'+stage+'-'+left,right,data,y,cases[left].argmax(1),cases[right].argmax(1))
        truth=cases['base'].argmax(1)==y
        def sets(q):
            new=q.argmax(1);corr=new==y
            return {'fixed':(~truth)&corr,'hurt':truth&(~corr),'any':cases['base'].argmax(1)!=new}
        a=sets(cases['syntax']);h=sets(cases['guard'])
        for kind,x in a.items():
            z=h[kind]
            overlap.append([tag,stage,kind,x.sum(),z.sum(),sum(x&z),sum(x|z),sum(x&~z),sum(z&~x),sum(x&z)/max(1,sum(x|z))])
        baseline=cases['guard'].argmax(1)
        for key in ['guard_syntax','syntax_guard']:
            pred=cases[key].argmax(1);hit=pred==y
            totals.append([tag,stage,key,sum(a['fixed']&~h['fixed']&hit),sum(h['fixed']&~hit),sum(~h['fixed']&~a['fixed']&hit&~truth),sum((baseline==y)&~hit),sum((baseline!=y)&hit)])
            for j,lab in enumerate(l):
                use=y==j
                num=np.sum(use);fix=sum(use&(baseline!=y)&hit);hurt=sum(use&(baseline==y)&~hit)
                classrows.append([tag,stage,key,lab,num,fix,hurt,100*(fix-hurt)/(18*num)])
 np.savez_compressed(P/'bc/interaction.npz',**scores)
 save('interaction-classes',classrows,'batch stage method label n fixed hurt pp_vs_guard')
 save('interaction-slices',slices,'control treatment field value n classes fixed hurt global_pp')
 print(save('interaction-overlap',overlap,'batch stage kind syntax guard both union syntax_only guard_only jaccard').query("stage=='final'").to_string(index=False))
 print(save('interaction-flow',totals,'batch stage method syntax_unique_kept lost_guard_fixed new_to_both hurt_vs_guard fixed_vs_guard').query("stage=='final'").to_string(index=False))
 res=save('interaction',recs,'batch stage control method part '+met)
 print(res.query("stage=='final' and part=='all'").round(5).to_string(index=False))
if __name__=='__main__':run()
