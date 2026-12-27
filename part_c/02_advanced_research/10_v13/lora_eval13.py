"""Recreate blinded evaluation groupings using the held prompt fold's learned adapter."""
from lora_fit13 import Reader,restore as restore_weights
from lora_data13 import *
from panels import *
from agreements import extdata
from reader_features13 import build
from sklearn.metrics import balanced_accuracy_score
from scipy.special import softmax
@torch.no_grad()
def predict(groups,text,subsets,name):
    ckpts=[]
    for j in range(5):
        file=root/f'fold-{j}.pt'
        ck=torch.load(file,map_location='cpu',weights_only=True);trained=ck['train']
        assert ck['fold']==j and ck['labels']==ds.l.tolist() and np.array_equal(trained,np.flatnonzero(ds.fold!=j))
        ckpts.append(ck['state'])
    sha0=hashlib.sha256((sha(Path(__file__))+str(groups)+str(list(text))+str(subsets)+''.join(sha(root/f'fold-{j}.pt') for j in range(5))).encode()).hexdigest()
    dest=root/(name+'-'+sha0[:16]);dest.mkdir(exist_ok=True)
    tok=tokens(text);lengths=np.array([sum(2+len(tok[j]) for j in a) for a in groups])
    bounds=np.r_[0,np.cumsum(list(map(len,groups)))]
    pred=np.full((bounds[-1],18),np.nan,'f4')
    prefix=read=None;start=time.time()
    for fold in sorted(set(subsets)):
        sel=np.flatnonzero(np.array(subsets)==fold)
        order=sel[np.argsort(-lengths[sel],kind='stable')]
        idx=0
        while idx<len(order):
            b=order[idx:idx+max(1,1536//lengths[order[idx]])];file=dest/f'{fold}-{idx}.npy'
            where=np.concatenate([np.arange(bounds[k],bounds[k+1]) for k in b])
            if not file.exists():
                if read is None:
                    prefix=stem()
                    read=Reader().eval()
                ids,lens,meta=prepare([groups[k] for k in b],tok)
                z=run_stem(prefix,ids,lens)
                def process(j):
                    restore_weights(read,ckpts[j])
                    return read(z,lens,meta).cpu().numpy()
                values=process(fold) if fold>=0 else np.mean([process(j) for j in range(5)],axis=0)
                assert np.isfinite(values).all() and values.shape==(len(where),18)
                tmp=file.with_suffix('.tmp.npy');np.save(tmp,values);tmp.replace(file)
            pred[where]=np.load(file)
            if not idx or (idx+len(b))//1200>idx//1200:print(name,fold,idx,len(order),round(time.time()-start,1))
            idx+=len(b)
    assert np.isfinite(pred).all()
    atomic(root/f'{name}-raw.npz',z=pred,digest=sha0)
    return pred
def standard(z):
    z=z.astype(float);return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(1.e-6)
def adjust(p,z,act):
    q=p.copy();q[act]=softmax(log(q[act])+.25*standard(z[act]),1)
    return q
def main(variant='lora13cv'):
    ds.init();groups,m=build()
    assert all(len(set(ds.fold[list(k)]))==1 for k in groups)
    z=predict(groups,ds.txt,[int(ds.fold[k[0]]) for k in groups],'cv')
    solo=z[:len(ds.txt)]
    seq=np.asarray(m['seq']);assert np.array_equal(seq[:len(solo)],np.arange(len(solo)))
    old=dict(np.load(P/'reader-logits.npz'))
    folder=P/variant;folder.mkdir(exist_ok=True)
    for mode in MODES:
        for it in range(30):
            name=mode+str(it);dest=folder/(name+'.npz')
            if dest.exists():continue
            t0=time.time();t=dict(np.load(D/'kpanels'/dest.name))
            ix=t['ix'];g=t['group'];r=m[name];assert np.array_equal(seq[r],ix)
            active=old['multi'][r];assert np.array_equal(active,r>=len(solo))
            out={}
            def add(key,p):
                out[key+'_pre']=p.argmax(1);out[key]=fusion.blend_batch(p,g).argmax(1)
            add('ridge',softmax(old['joint'][r].astype(float),1))
            for key,w in [('solo',solo[ix]),('joint',z[r])]:add(key,softmax(w.astype(float),1))
            for tag in ['calD','e11']:
                p=ds.kapply(ds.pb(tag,ix),ds.l,ds.z[ix]);add(tag,p)
                assert np.array_equal(out[tag],t['pred'][:,list(t['names']).index(tag+'K')])
                for key,w in [('solo',solo[ix]),('joint',z[r])]:add(tag+'_'+key,adjust(p,w,active))
            atomic(dest,ix=ix,group=g,accepted=active,pred=np.stack(list(out.values()),1).astype('u1'),names=list(out),times=[time.time()-t0],seed=t['seed'],retry=t['retry'])
    pairs=[]
    for pre in ['_pre','']:
        for tag in ['calD','e11']:
            pairs.extend([(tag+pre,tag+'_joint'+pre),(tag+pre,tag+'_solo'+pre),(tag+'_solo'+pre,tag+'_joint'+pre)])
        pairs.extend([(k+pre,'joint'+pre) for k in ['solo','ridge']])
    rescore.O=O;rescore.P=P;rescore.compare(variant,variant+'_',contrasts=pairs)
def outside(report_name='lora-external'):
    ds.init();original=extdata();fixed=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
    out={};rows=[];orig=np.load(P/'bc/group-scores.npz')
    idx=pd.Index(list(dict.fromkeys(j for _,_,_,_,ids,_,_,_ in original for j in ids)))
    txt=fixed.loc[idx].text.to_list()
    keys=[hashlib.sha256(t.encode()).digest() for t in txt]
    groups=[(j,) for j in range(len(txt))]
    ranges={};start=len(txt)
    for name,p,g,l,ids,y,t,m in original:
        mapping=idx.get_indexer(ids)
        for h in np.unique(g[g>=0]):
            groups.extend(a for a in partition(mapping[g==h],keys) if len(a)>1)
        end=sum(map(len,groups));ranges[name]=slice(start,end);start=end
    seq=np.concatenate(groups);z=predict(groups,txt,[-1]*len(groups),'external')
    for name,p,g,l,ids,y,t,m in original:
        i=idx.get_indexer(ids);cols=pd.Index(ds.l).get_indexer(l)
        assert np.array_equal(ds.l[cols],l) and np.array_equal(fixed.loc[ids].model.to_numpy(),l[y])
        solo=z[i][:,cols];joint=solo.copy();where=pd.Index(ids).get_indexer(idx[seq[ranges[name]]])
        assert min(where)>=0 and np.all(g[where]>=0) and len(set(where))==len(where)
        joint[where]=z[ranges[name]][:,cols]
        active=np.isin(np.arange(len(i)),where)
        for tag,base in [('K',p),('guard',orig[name+'protectpre'])]:
            for key,w in [('solo',solo),('joint',joint)]:
                q=adjust(base,w,active)
                for stage,b,a in [('pre',base,q),('final',fusion.blend_batch(base,g),fusion.blend_batch(q,g))]:
                    out[name+tag+key+stage]=a
                    for part,mask in m.items():rows.append([name,tag,key,stage,part,*metrics(b[mask],a[mask],y[mask],t[mask])])
    atomic(root/'external-replay.npz',**out)
    report=save(report_name,rows,'batch control method stage part '+met)
    print(report.query("part=='all' and stage=='final'").round(4).to_string(index=False))
if __name__=='__main__':
    if not (O/'lora13cv_paired.csv').exists():main()
    if not (O/'lora-external.csv').exists():outside()
