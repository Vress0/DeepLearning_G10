def k_apply(p,labels,ix,kimi,ref,texts,summary):
    def stat(t,n):
        a=t[:span(t)].astype('d').copy()
        need(len(a)>0 and np.isin(a[:,3],[0,1]).all(),'rank field')
        a[:,3]=1-a[:,3]
        return summary.one(a,n)
    need(kimi.shape==ref.shape==(len(ix),192,4),'token arrays')
    rows=[]
    for i,a,b in zip(ix,kimi,ref):
        n=len(texts[i])
        k=stat(a,n);r=stat(b,n)
        rows.append([k[z] for z in K_FIELDS]+[k[z]-r[z] for z in K_D])
    model=K_COEF
    z=(np.asarray(rows)-model['mu'])/model['sd']
    ll=(z@np.asarray(model['w']).T+model['b']).ravel()+np.log(17)
    need(len(ll)==len(ix) and np.isfinite(ll).all(),'likelihood')
    out=p.copy();c=list(labels).index('kimi-k3')
    logits=np.log(np.maximum(p[ix],1e-30));logits[:,c]+=.7*np.clip(ll,-6.5,6.5)
    out[ix]=softmax(logits,axis=1)
    return out,ll
def k_contrast(p,labels,texts,root,tmp,left,meta):
    # Fresh process isolates optional streamed reads from the frozen baseline.
    c=list(labels).index('kimi-k3')
    active=np.flatnonzero((np.argsort(-p)[:,:3]==c).any(1)&(p[:,c]>.06)&(p.max(1)<.98))
    active=active[np.argsort(-p[active,c]*(1-p[active,c]),kind='stable')]
    meta['contrast']={'eligible':len(active)}
    if not len(active) or left()<6000:
        meta['contrast']['status']='empty' if not len(active) else 'budget'
        return p
    active=active[:500]
    try:
        clear()
        program=tmp/'contrast.py';program.write_text(K_WORKER)
        inp=tmp/'contrast.json';inp.write_text(json.dumps(dict(texts=[texts[i] for i in active])))
        out=tmp/'contrast.npz'
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        subprocess.run([sys.executable,'-u',str(program),str(inp),str(out)],env=env,check=True,timeout=min(8500,left()-180))
        with np.load(out) as d:
            rows=d['idx']
            need(len(rows)>0 and rows.min()>=0 and rows.max()<len(active) and len(np.unique(rows))==len(rows),'invalid K rows')
            ix=active[rows]
            result,ll=k_apply(p,labels,ix,d['k'],d['r'],texts,token_summary(root))
            need(np.allclose(result.sum(1),1) and np.isfinite(result).all(),'invalid posterior')
            meta['contrast'].update(status='applied',rows=len(ix),changed=int((result.argmax(1)!=p.argmax(1)).sum()),seconds=d['seconds'].tolist(),peak=d['peak'].tolist())
            return result
    except Exception as exc:
        meta['contrast']['status']='fallback';meta['contrast']['error']=type(exc).__name__
        traceback.print_exc(limit=2)
        return p
