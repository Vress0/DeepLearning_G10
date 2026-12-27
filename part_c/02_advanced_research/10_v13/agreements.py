from plus_panels import *
def update(p,l,v,which):
    # The meaning of log odds depends on the two frozen signal sources.
    a,b,r=v.T
    same=(a*b>0);both=np.where(same,np.sign(a)*np.minimum(abs(a),abs(b)),0)
    if which=='both':s=both
    if which=='majority':s=np.median(v,axis=1)
    if which=='protected':s=np.where(same&((r*a>0)|(np.abs(r)<.1)),(a+b+r)/3,0)
    if which=='opposite':
        # Track high confidence in the syntax model; only change if another view corroborates.
        s=np.where((a*b>0)|(a*r>0),a,0.)
    return modify(p,l,F,np.c_[-s/2,s/2])
variants=['both','majority','protected','opposite']
def inputs(source,idx):
    out=[]
    for name in ['syntax','surface','rhythm']:
        a=np.load(P/f'flash-{name}.npz')
        j=pd.Index(a[source+'_ids']).get_indexer(idx);assert j.min()>=0
        out.append(a[source][j])
    return np.column_stack(out)
def extdata():
 a,k,d,y,m=external();ex=old('external11')
 return [('scale',k['post'],k['clusters'],k['labels'],d.index,y,d.ancestry_group_id.values,m),('dev',restore(old('k-validation')['devdirect'],ex['clusters']),ex['clusters'],ex['labels'],ex['ids'],ex['y'],ex['groups'],{'all':np.ones(len(ex['ids']),bool)})]
def run():
 ds.init();v=inputs('official',ds.ids);rows=[];pred={}
 for data,p,g,l,ids,y,t,m in extdata():
    w=inputs('external',ids)
    for key in variants:
        q=update(p,l,w,key);pred[data+key]=q
        for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
            before=fusion.blend_batch(p,hg);after=fusion.blend_batch(q,hg)
            for part,mask in m.items():rows.append([data,key,st,part,*metrics(before[mask],after[mask],y[mask],t[mask])])
 np.savez_compressed(P/'agree.npz',**pred)
 r=save('agree',rows,'data key stage part '+met)
 print(r.query('part=="all" and stage=="final"').pivot(index='key',columns='data',values='delta_pp'))
 def test(tag,ix,b,z,base):return {k:update(base,ds.l,v[ix],k) for k in variants}
 replay('agree13',test,variants)
if __name__=='__main__':run()
