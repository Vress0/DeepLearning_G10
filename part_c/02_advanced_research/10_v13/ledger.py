from common13 import *
from v13_compare import compare
from kimi_run12 import select
def run():
 a,k,d,y,parts=external();l=k['labels'];c=list(l).index('kimi-k3')
 pred={'V11':a['before'],'PB115':a['after'],'K':k['after']}
 out=[];rec=[];flow=[]
 f=P/'manifest.csv'
 pd.DataFrame(dict(id=d.index,true_model=d.model,source=d.access_provider+'|'+d.evidence_tier)).to_csv(f,index=False)
 for v,r in pred.items():pd.DataFrame(dict(id=d.index,model=l[r.argmax(1)])).to_csv(P/(v+'.csv'),index=False)
 for x,z in [('V11','PB115'),('PB115','K'),('V11','K')]:
    tag=x+'-'+z
    j=compare(f,P/(x+'.csv'),P/(z+'.csv'))
    (O/(tag+'.json')).write_text(json.dumps(j,indent=2))
    for lab,b in j['class'].items():
        rec.append([tag,lab,b['rows'],b.get('fix',0),b.get('harm',0),b.get('both_wrong_different',0),b['recall_before'],b['recall_after'],b['recall_after']-b['recall_before'],b['net_pp']])
    u=metrics(pred[x],pred[z],y,d.ancestry_group_id.values);assert abs(u[5]-j['delta_pp'])<1e-9
    out.append([tag,*u]);flow.extend(dict(method=tag,**r) for r in j['transitions'])
 table=save('class-ledger',rec,'method label n fixed hurt wrong_switch recall_before recall_after delta_recall contribution_pp')
 print(save('paired',out,'method '+met).round(6).to_string(index=False))
 save('flows',flow)
 before=k['before'].argmax(1);after=k['after'].argmax(1);active=select(k['raw'],l)
 tag=np.select([before==after,(before!=y)&(after==y),before==y],['same','fixed','hurt'],'wrong_switch')
 kt=pd.DataFrame(dict(id=d.index,truth=l[y],pre=l[k['raw'].argmax(1)],post=l[k['post'].argmax(1)],before=l[before],after=l[after],type=tag,selected=active,chain=(~active)&(before!=after),cluster=k['clusters'],rank=(-k['raw']).argsort(1).argsort(1)[:,c]+1,length=d.text.str.len().values,competitor=l[np.where(np.arange(18)==c,-1,k['raw']).argmax(1)]))
 kt.to_csv(P/'K-diagnostics.csv',index=False)
 t=kt.query("type!='same'");print(t.groupby(['type','selected','truth','before','after']).size().to_string()[:1300])
 print('K',[(int(((b==c)&(y==c)).sum()),int(((b==c)&(y!=c)).sum())) for b in [before,after]],'eligible',active.sum(),'miss',sum((~active)&(y==c)),'dev',parts['development'].sum())
 kt=kt[(before==c)|(after==c)|(y==c)].copy();kt['length']=pd.cut(kt.length,[0,500,900,1400,np.inf]);kt.groupby(['rank','competitor','length','selected','type','truth'],observed=True).size().to_csv(O/'k-bins.csv')
 d.groupby(['model','evidence_tier','access_provider','requested_model','returned_model']).size().to_csv(O/'quality-4k.csv')
 dev=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id').loc[old('external11')['ids']]
 ov=[(key,d[key].isin(dev[key]).sum(),len(set(d[key])&set(dev[key]))) for key in ['text','prompt_id','ancestry_group_id']]
 save('overlap',[('id',parts['development'].sum(),len(set(d.index)&set(dev.index))),*ov],'field rows distinct')
if __name__=='__main__':run()
