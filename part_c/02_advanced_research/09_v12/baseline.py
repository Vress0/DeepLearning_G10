from inventory12 import *
import numpy as np
from learning import s,score,log,softmax
from v12_paired_ba import diagnose
import fusion
def init():
 s.setup()
 d=np.load(OLD/'folds0/pred.npz');g=np.load(OLD/'live_pair_oof.npz');ref=np.load(OLD/'live-calD.npz')
 for f in (d,g,ref):
    assert np.array_equal(s.data.id,f['ids']) and np.array_equal(s.labels,f['labels']) and np.array_equal(f['fold'],s.fold)
 assert np.array_equal(s.y,ref['true'])
 p=d['calD'];q=fusion.queue(p,s.labels);assert g['live'][q].all()
 z=g['z'];r=fusion.specialist(p,s.labels,q,z[q],.75)
 np.testing.assert_allclose(r,ref['p'],atol=1e-12)
 return p,q,r,z
def clusters():
 out=np.full(len(s.y),-1)
 for k,(t,v) in enumerate(s.split):
    enc=fusion.encoder(s.txt[t]);cut=fusion.confidence(enc(s.txt[t]),s.groups[t])
    a=fusion.predict_clusters(enc(s.txt[v]),s.txt[v],cut)
    out[v]=np.where(a>=0,a+10000*k,-1)
 return out
def check(row):
    if not row.id.is_unique or len(row)!=len(s.y) or set(row.id)!=set(s.data.id):raise ValueError('invalid rows')
    frame=s.data[['id','prompt_id','fold','model']].rename(columns={'model':'true_model'})
    x=frame.merge(row,on='id',how='outer',validate='one_to_one',suffixes=('','_ref'),indicator=True)
    assert x._merge.eq('both').all()
    for k in ['prompt_id','fold','true_model']:
        assert (x[k]==x.pop(k+'_ref')).all()
    assert set(x.true_model)==set(s.labels) and set(x.before)|set(x.after)<=set(s.labels)
    return x.drop(columns='_merge')
def diag():
    p,q,r,z=init();g=clusters();ix=np.arange(len(p))
    b=fusion.blend_batch(p,g);a=fusion.blend_batch(r,g)
    pre=np.load(OLD/'actual-combined-full.npz')
    j=list(pre['names']).index('calD')
    for h,m in [(p,0),(r,2),(b,3),(a,4)]:
        assert np.array_equal(h[pre['idx']].argmax(1),pre['pred'][:,j,m])
    selected=np.isin(ix,q)
    np.savez(P/'reference.npz',p=p,glm=r,group=g,selected=selected,b=b,a=a,z=z,ids=s.data.id.to_numpy(str),fold=s.fold,y=s.y,labels=s.labels.astype(str))
    for k,left,right in [('pre',p,r),('post',b,a)]:
        old=left.argmax(1);new=right.argmax(1)
        rows=pd.DataFrame(dict(id=s.data.id,prompt_id=s.groups,fold=s.fold,true_model=s.labels[s.y],before=s.labels[old],after=s.labels[new]))
        rows=check(rows)
        assert np.array_equal(rows.id,s.data.id)
        idx=np.sort(p,axis=1)
        cc=fusion.glm_cols(s.labels);zz=np.sort(z[:,cc],axis=1)
        rows['length']=np.array(list(map(len,s.txt)))
        rows['glm_gap']=np.where(selected,zz[:,-1]-zz[:,-2],np.nan)
        rows['margin']=idx[:,-1]-idx[:,-2]
        rows['selected']=selected;rows['matched']=g>=0
        rows['outcome']=np.select([(old==new),(old==s.y),(new==s.y)],['unchanged','hurt','fixed'],default='wrong_switch')
        rows['pp']=100*((new==s.y).astype(int)-(old==s.y).astype(int))/(18*np.bincount(s.y)[s.y])
        file=P/f'{k}.csv';rows.to_csv(file,index=False)
        d=diagnose(file);assert abs(d['delta_pp']-rows.pp.sum())<1e-9
        (O/f'{k}.json').write_text(json.dumps(d,indent=2))
        print(k,[d[u] for u in ('before_BA','after_BA','fixes','harms','delta_pp','paired_prompt_CI95_pp','oracle_restore_harms_only_pp')],rows.outcome.value_counts().to_dict())
        for n in ['margin','glm_gap','length']:rows[n]=pd.cut(rows[n],{'margin':[-1,.02,.1,.25,.5,1.01],'glm_gap':[-1,.25,.5,1,2,4,10000],'length':[-1,300,600,900,1500,1e7]}[n]).astype(str)
        parts=[]
        for col in ['true_model','before','after','prompt_id','fold','length','margin','glm_gap','matched','selected']:
            a1=rows.groupby([col,'outcome'],dropna=False).pp.agg(['size','sum']).reset_index().rename(columns={col:'value'});a1['dimension']=col;parts.append(a1)
        pd.concat(parts).to_csv(O/f'breakdown-{k}.csv',index=False)
        rows.groupby(['true_model','before','after','outcome']).pp.agg(['size','sum']).to_csv(O/f'transition-{k}.csv')
        print(d['remaining_errors'][:3])
if __name__=='__main__':diag()
