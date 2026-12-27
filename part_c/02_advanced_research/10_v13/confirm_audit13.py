"""Break down a *validated* same-pass confirmation run. Does not fit or choose models."""
from common13 import *
from runs13 import cause,version
import sys
def run(name):
    assert name in ['guard','flash']
    tag='exact-confirm' if name=='guard' else 'confirm-joint'
    prefix='guard-' if name=='guard' else ''
    folder=P/(tag+'-v'+str(version(tag)))
    assert not cause(folder) and json.load(open(folder/'status.json'))['status']=='COMPLETE'
    claim=pd.read_csv(O/(prefix+'confirm.csv')).query("stage=='final'").set_index('group')
    r=np.load(folder/'replay.npz');l=r['labels'];p=r['before'];q=r['after']
    ids=pd.read_csv(P/'confirm_ids.csv',index_col=0)
    t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[ids.index]
    y=t.model.map(list(l).index).values;g=t.ancestry_group_id.values
    assert np.array_equal(r['ids'],np.random.default_rng(8443).permutation([f'unlabeled-{j:04d}' for j in range(len(t))]))
    assert np.array_equal(pd.read_parquet(folder/'submission.parquet').set_index('id').loc[r['ids']].model,l[q.argmax(1)])
    assert len(ids)==2231 and ids.fresh.sum()==696
    assert np.isclose(metrics(p,q,y,g)[5],claim.at['all','delta_pp'])
    masks={'new_topics':ids.fresh.values,'known_topics':~ids.fresh.values}
    classes=np.intersect1d(*[np.unique(y[v]) for v in masks.values()])
    data=[]
    for key,m in masks.items():
        ix=m&np.isin(y,classes)
        data.append([name,'common',key,*metrics(p[ix],q[ix],y[ix],g[ix])])
    for field in ['access_provider','prompt_origin','evidence_tier','generation_split']:
        for val in sorted(t[field].unique()):
            ix=t[field].values!=val
            if ix.sum()==0:continue
            data.append([name,field,'omit '+val,*metrics(p[ix],q[ix],y[ix],g[ix])])
    pre=r['base'].argmax(1)==y;adj=r['adjusted'].argmax(1)==y
    post=p.argmax(1)==y;out=q.argmax(1)==y
    tr=[]
    for m,idx in [('all',np.ones(len(y),bool)),*masks.items()]:
        for cat,early,late in [('fixed',~pre&adj,~post&out),('hurt',pre&~adj,post&~out)]:
            tr.append([name,m,cat,sum(idx&early),sum(idx&early&late),sum(idx&early&~late),sum(idx&~early&late),sum(idx&late)])
    print(save(name+'-confirm-sources',data,'method dimension condition '+met).round(4).to_string(index=False))
    print(save(name+'-confirm-order',tr,'method group event early retained lost new final'))
if __name__=='__main__':run(sys.argv[1])
