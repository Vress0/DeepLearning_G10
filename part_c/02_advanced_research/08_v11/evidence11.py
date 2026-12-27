"""Combine separately streamed token statistics with weights fitted on official training rows."""
import numpy as np
import importlib.util
def token_summary(root):
    f=locate(root,'pbfeat.py',('/name-that-llm-pipeline-code/',))
    need(file_digest(f)==GLM_FILES['pbfeat.py'],'GLM feature functions changed')
    spec=importlib.util.spec_from_file_location('pbfeat',f)
    fn=importlib.util.module_from_spec(spec);spec.loader.exec_module(fn)
    return fn
def classify(m,x,labels):
    names=m['labels'].tolist()
    assert sorted(names)==sorted(labels),'bad head labels'
    y=(x-m['mu'])/m['sd']@m['w'].T+m['b']
    return y[:,[names.index(t) for t in labels]]
def language(home,texts,labels):
    parts=[]
    for view in ('word','char'):
        f=HashingVectorizer(n_features=2**18,ngram_range=(1,2) if view=='word' else (3,5),analyzer=view,alternate_sign=False,norm=None,token_pattern=r'(?u)\w+|[^\s\w]' if view=='word' else None,dtype=np.float32)
        with np.load(home/(view+'_G10.npz')) as m:
            tf=TfidfTransformer(sublinear_tf=True);tf.idf_=m['idf']
            score=tf.transform(f.transform(texts))@m['coef'].T+m['bias']
            parts.append(score)
    with np.load(home/'pool_lr.npz') as h:return classify(h,np.column_stack(parts),labels)
def span(v):
    # Entropy can legitimately round to 0 on confident tokens.
    support=np.flatnonzero(np.any(v!=0,axis=1))
    return int(support[-1]+1) if len(support) else 0
def mkpairs(fn,home,idx,other,a,b,labels):
    pairs=[];known=[];ix={row:j for j,row in enumerate(other)}
    for j,r in enumerate(idx):
        if r not in ix:continue
        g=a[j];f=b[ix[r]]
        k=span(g)
        n=span(f)
        if k!=n or n<4:continue
        cols=fn.features(f[:n,:4],g[:n,:4],1,512)
        if np.isfinite(cols).all():
            known.append(r);pairs.append(cols)
    if not pairs:return np.array([],int),np.empty((0,18))
    with np.load(home/'pairfull.npz') as m:
        use=[fn.NAMES.index(n) for n in m['columns']]
        z=classify(m,np.asarray(pairs)[:,use],labels)
    return np.array(known),z
def report_for(out):
    return {'count':len(out['idx']),'seconds':float(out['elapsed']),'peak_mib':out['peak'].tolist()}
def adjust_kimi(p,labels,ik,d,ig,g):
    # LP from the independent reference model on the identical passages, same token limit.
    mapping={r:j for j,r in enumerate(ig)}
    stats=[]
    for r in ik:
        scores=g['token'][mapping[r]]
        scores=scores[:span(scores),0]
        stats.append([scores.mean(),scores[16:].mean() if len(scores)>16 else scores.mean()])
    x=np.column_stack([d['raw'],np.array(stats)])
    o=(x-np.array(KPARAM['mean']))/np.array(KPARAM['scale'])
    idx=labels.index('kimi-k3')
    diff=np.clip(o@np.array(KPARAM['W'])[:,idx],-3.0,3.0)
    output=p.copy()
    # Restrict the change to Kimi and the two strongest alternatives.
    for j,r in enumerate(ik):
        options=[idx]+[c for c in np.argsort(-p[r]) if c!=idx][:2]
        chosen=p[r,options]
        delta=d['z'][j,options]*PARAM['kprobe']
        delta[0]+=diff[j]*PARAM['kcontrast']
        output[r,options]=softmax(np.log(chosen.clip(1e-30))+delta)*chosen.sum()
    return output
