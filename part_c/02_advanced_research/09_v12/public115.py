"""Run the published logistic/GBDT committee on the actual INT4 archive; no full-fit predictions on train."""
from pair12 import *
import v1_stage as pb
import time
def run():
 s.setup();labels=list(s.labels);tr=s.data
 x=pd.read_parquet(next(OLD.glob('data/*code/pb_train_int4_d9.parquet'))).set_index('id').loc[tr.id]
 sp=json.load(open(P/'assets/ntl-prefixb-full-115/spec.json'))
 x=x[sp['features_54']+sp['features_61']]
 public=json.load(open(P/'public/A/ll_model.json'))
 assert x.shape==(2699,115)
 out=np.zeros((len(x),18));extra={}
 for k,(t,v) in enumerate(s.split):
    dest=P/f'pb115-{k}.npy'
    if not dest.exists():
        tick=time.time();result=pb.predict_pb115(x.values[t],s.y[t],x.values[v],18)
        np.save(dest,result);print(k,time.time()-tick)
    out[v]=np.load(dest)
 for name in ['calD','27Bproxy','six']:
    p=np.load(OLD/'likelihood.npz')[name];gl=action(p,np.load(OLD/'likelihood.npz')['joint'],qmask(p,'base'))
    candidates={}
    for w in [.55,0,1]:
        q=p.copy()
        for t,v in s.split:
            z=log(p[v]);order=np.argsort(-p[v][:,fusion.glm_cols(labels)[:2]].sum(1),kind='stable')
            sel=order[:int(len(v)*.4)];ll=out[v[sel]]
            delta,info=pb.compute_hybrid_delta(z,ll,labels,public['W'],public['entropy_ref'],hybrid_alpha=w)
            if w==.55:
                ramp=np.clip((np.arange(len(sel))/len(v)-.3)/.1,0,1)
                delta+=.1*ramp[:,None]*(info['w3']*pb.marginal_logodds(ll,labels)-info['w18']*ll)
            q[v[sel]]=softmax(z[sel]+delta,1)
        candidates['hybrid'+str(w)]=q
    candidates['PB115_intra']=action(p,out,qmask(p,'base'))
    candidates['noGLM']=p
    for length in [160,256,384]:
        a=pd.read_csv(P/f'assets/glm53-user-prefix-likelihood-ntl-train/features_{length}.csv',dtype={'id':str}).set_index('id').loc[tr.id].to_numpy()
        pred=np.zeros_like(out)
        for t,v in s.split:pred[v]=apply(fit(a[t],s.y[t],.05),a[v])
        candidates['user'+str(length)]=action(p,pred,qmask(p,'base'))
    report(gl,candidates,'pb-'+name)
if __name__=='__main__':run()
