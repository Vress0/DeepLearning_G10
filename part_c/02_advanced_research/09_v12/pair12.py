from gate12 import *
from blind12 import *
import sys
sys.path.insert(0,str((P/'public/A').resolve()))
import atlas_rules as ar,sibling_variant as sv
def atlas_inputs(labels,ids):
 a=np.load(P/'atlastable.npz');i=pd.Index(a['ids']).get_indexer(ids);assert i.min()>=0
 assert (a['labels'][a['y'][i]]==s.data.model).all()
 return a['ll'][i][:,[list(a['labels']).index(v) for v in labels]],a['n'][i]
def atlas(p,frame,labels,train,y,l,n,val,lengths,variant=True):
 rows,pairs,gaps=ar.request(frame,log(p),p.argmax(1),np.zeros(len(p),bool),labels,True)
 size=lengths[rows];values=val[rows[:,None],pairs]
 votes=ar.compare(ar.fit_pairs(l,y,n),pairs,size,values)
 flip=sv.choose(train,l,y,n,labels,pairs,gaps,size,values,votes) if variant else ar.WEIGHT*votes>gaps
 q=p.copy();i=rows[flip];a,b=pairs[flip].T
 q[i,a],q[i,b]=p[i,b],p[i,a]
 return q
def overview():
 s.setup();r=np.load(P/'reference.npz');gl=r['glm'];y=s.y;labels=list(s.labels)
 l,n=atlas_inputs(labels,s.data.id)
 x=[]
 for view in ('word','mask'):
    a=np.load(P/f'svc-{view}.npz');assert np.array_equal(a['labels'],s.labels) and np.array_equal(a['ids'],r['ids'])
    x.append(a['logits'])
 m=punctuation(s.txt,labels);out={'punct':penalty(gl,m,.05)}
 pres=[];stats=[]
 for k,(t,v) in enumerate(s.split):
    _,_,ip,ig=inner(k)
    pre=action(ip,ig,qmask(ip,'base'))
    mask=np.triu(np.ones((18,18),bool),1)
    counts=np.zeros((18,18));np.add.at(counts,(s.y[t],pre.argmax(1)),1)
    err=(counts+counts.T)*mask
    pairs=[np.unravel_index(i,(18,18)) for i in np.argsort(-err.ravel())[:3]]
    def add(key,res):out.setdefault(key,gl.copy())[v]=res
    p=gl[v];z=log(p);cols=np.argsort(-p,axis=1)[:,:2];gap=-np.diff(np.take_along_axis(z,cols,1),axis=1).ravel()
    for i,j in pairs:
        pres.append([k,labels[i],labels[j],err[i,j]])
        ids=t[np.isin(s.y[t],[i,j])];use=np.isin(cols,[i,j]).all(1)&(gap<1.75);ix=np.flatnonzero(use)
        inputs=[log(pre)[:,i]-log(pre)[:,j]]+[a[t,i]-a[t,j] for a in x]
        tests=[z[:,i]-z[:,j]]+[a[v,i]-a[v,j] for a in x]
        for key,feat in [('cal',[0]),('word',[0,1]),('mask',[0,2]),('dual',[0,1,2]),('reject',[0,1,2])]:
            xx=np.column_stack(inputs)[:,feat];xt=np.column_stack(tests)[:,feat]
            fitrows=np.isin(s.y[t],[i,j])
            model=fit(xx[fitrows],(s.y[ids]==i).astype(int),.15)
            delta=apply(model,xt).ravel()
            if key=='reject':ii=ix[np.abs(delta[ix])>.5]
            else:ii=ix
            zz=np.column_stack([delta[ii],np.zeros(len(ii))])
            new=change(p,ii,[i,j],zz)
            out.setdefault(key,gl.copy())[v[ii]]=new[ii]
            stats.append([k,labels[i],labels[j],key,len(ii),sum(~np.isin(s.y[v[ii]],[i,j])),sum((new.argmax(1)!=p.argmax(1))&~np.isin(s.y[v],[i,j]))])
    for key,mat in [('W',x[0]),('M',x[1]),('WM',np.column_stack(x))]:
        raw=softmax(apply(fit(mat[t],y[t],.03),mat[v]),1)
        add('single'+key,raw);add('mean'+key,(p+raw)*.5)
    for tag,var in [('simple',False),('paired',True)]:
        add('atlas_'+tag,atlas(p,s.data.iloc[v].reset_index(drop=True),labels,s.data.iloc[t].reset_index(drop=True),y[t],l[t],n[t],l[v],n[v],var))
    # Controlled replacement of the pair specialist by an independent, all-label likelihood head.
    dif=(l-l.mean(1,keepdims=True))*np.sqrt(n[:,None])
    at=apply(fit(dif[t],y[t],.04),dif[v])
    add('llall',softmax(at,1));add('llblend',softmax(z+.24*at,1))
 pd.DataFrame(pres,columns='fold a b errors'.split()).to_csv(O/'priorities.csv',index=False)
 pd.DataFrame(stats,columns='fold a b head selected wrong_group wrong_group_changed'.split()).to_csv(O/'routes.csv',index=False)
 report(gl,out,'pair')
 a=np.load(P/'gate.npz')['live_only_accept'];raw=r['p'].argmax(1);prior=gl.argmax(1);now=a.argmax(1)
 bad=(raw==y)&(prior!=y)
 print('restored',sum(bad&(now==y)),sum((prior==y)&(now!=y)))
 pd.DataFrame(dict(id=s.data.id,bad=bad,restored=bad&(now==y),hurt=(prior==y)&(now!=y))).to_csv(P/'restore.csv',index=False)
def report(base,out,key):
 np.savez(P/f'{key}-variants.npz',ids=s.data.id.to_numpy(str),labels=s.labels.astype(str),**out)
 rows=[]
 for name,q in out.items():
    assert np.allclose(q.sum(1),1) and np.isfinite(q).all()
    rows.append([name,*measure(base,q,s.y,s.groups),*[100*(score(s.y[v],q[v])-score(s.y[v],base[v])) for t,v in s.split]])
 df=pd.DataFrame(rows,columns='method BA0 BA pp lo hi fixed hurt f0 f1 f2 f3 f4'.split())
 df.to_csv(O/f'{key}.csv',index=False);print(df.iloc[:,[0,2,3,4,5,6,7]].round(3).to_string(index=False))
if __name__=='__main__':overview()
