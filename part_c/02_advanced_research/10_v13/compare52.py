"""Reconcile ALL 1080 IDs with prior replays. A stage-by-stage counterfactual, not an LB estimate."""
from common13 import *
def parts(t):
 for c in ['access_provider','serving_provider','prompt_origin','evidence_tier','generation_split','model','returned_model','requested_effort','api_route']:
    yield c,t[c].replace('','unknown')
 yield 'length',pd.cut(t.text.str.len(),[-1,600,1000,1500,2000,3000,np.inf]).astype(str)
 yield 'density',pd.cut(t.groupby('ancestry_group_id').model.transform('size'),[0,1,2,4,8,18,1000]).astype(str)
 yield 'format',pd.Series(np.select([t.text.str.contains(r'(?m)^\s*(?:[#*-]|\d+\.)\s'),t.text.str.contains('\n\n'),t.text.str.contains('\n')],['list','multi','lines'],'paragraph'),index=t.index)
 yield 'long_dash',t.text.str.contains('—')
 yield 'genre_hint',pd.Series(np.select([t.prompt.str.contains(r'(?i)poem|sonnet|lyric|verse'),t.prompt.str.contains(r'(?i)story|fiction|dialogue|character'),t.prompt.str.contains(r'(?i)essay|persua|argue|editorial'),t.prompt.str.contains(r'(?i)explain|teach|instruct')],['verse','story','argument','explanation'],'other'),index=t.index)
def cut(rows,a,b,t,y,x,z):
 w=100/len(np.unique(y))/np.bincount(y)[y];dx=((z==y)*1-(x==y))*w
 for key,v in parts(t):
    sums=[]
    for val in v.unique():
        i=(v==val).values
        gain=dx[i].sum();sums.append(gain)
        rows.append([a,b,key,val,i.sum(),len(np.unique(y[i])),sum(dx[i]>0),sum(dx[i]<0),gain])
    assert abs(sum(sums)-dx.sum())<1e-9
def run():
 f=P/'audit-v52-v1'
 proof=json.loads((f/'v52-proof.json').read_text())
 print(str(proof)[:500])
 assert proof['digest']=='8c9d2b3fe0dabf56d4fa6f973702cca0a8cfac1274f91572d34b2796442c1fa9' and proof['cap']==.02
 live=json.load(open(f/'kernel-metadata.json'))
 assert cells(f/live['code_file'])==cells(P/'package-audit-v52/v13.ipynb')
 ex=old('external11');ids=ex['ids'];l=ex['labels'];y=ex['y']
 t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[ids]
 assert np.array_equal(l[y],t.model)
 topic=t.ancestry_group_id.to_numpy()
 replay=['external-%04d'%i for i in range(len(ids))]
 pred={'V11':ex['final'].argmax(1)}
 for tag,path,field in [('PB','packed12','p'),('Klocal','k-validation','devdirect'),('A','replay-A','submission'),('C','replay-C','submission')]:
    r=old(path);pre='dev' if tag=='Klocal' else ''
    assert np.array_equal(r[pre+'ids'],ids) and np.array_equal(r[pre+'labels'],l)
    pred[tag]=r[field].argmax(1) if r[field].ndim==2 else r[field]
 pred['V13local']=np.load(P/'union-compare.npz')['devconfirmedfinal'].argmax(1)
 for nm in ['step-028','step-042','step-045','step-051','step-054','step-063','submission']:
    a=pd.read_parquet(f/(nm+'.parquet'))
    assert list(a)==['id','model'] and a.id.is_unique and set(a.id)==set(replay) and a.model.isin(l).all()
    pred['V52' if nm=='submission' else nm]=a.set_index('id').loc[replay].model.map(list(l).index).values
 assert np.array_equal(pred['V52'],pred['step-063'])
 np.savez(P/'v52-comparison.npz',ids=ids,labels=l,y=y,**pred)
 pairs=[(a,'V52') for a in ['V11','PB','Klocal','V13local','A','C']]+[('A','C'),('Klocal','A'),('Klocal','C')]
 stages=['step-028','step-042','step-045','step-051','step-054','step-063']
 pairs.extend(zip(stages,stages[1:]))
 rows=[];slices=[];labels=[]
 for a,b in pairs:
    x=pred[a];z=pred[b]
    rows.append([a,b,(x!=z).sum(),*metrics(np.eye(18)[x],np.eye(18)[z],y,topic)])
    cut(slices,a,b,t,y,x,z)
    for i,k in enumerate(l):
        sel=y==i
        labels.append([a,b,k,sel.sum(),(x[sel]==i).sum(),(z[sel]==i).sum(),100*((z[sel]==i).mean()-(x[sel]==i).mean())/18])
 dif=[]
 for x,z in zip(['step-020','step-033','step-035','step-039','step-041','step-047'],stages):
    dif.append([x,z,np.sum(old('replay-A')[x]!=pred[z])])
 print(save('stages52',dif,'A V52 different'))
 print(save('compare52',rows,'baseline treatment changes '+met).round(6).to_string(index=False))
 save('slices52',slices,'baseline treatment field value n classes fixed hurt global_pp')
 save('classes52',labels,'baseline treatment label n before after global_pp')
if __name__=='__main__':run()
