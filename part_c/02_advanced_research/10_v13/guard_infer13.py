def guarded(p,l,records):
    # Preserve the three absolute likelihood masses. Only compare texts read as a group by both models.
    multi=np.ones(len(p),bool);score=np.zeros_like(p,dtype=float)
    for tag,w,temp in [('q14',.154,1.0122),('phi',.1184,.9482)]:
        r=records[tag];idx=[list(r['labels']).index(k) for k in l];multi&=r['multi']
        z=r['plain'][:,idx].astype(float)/temp+.15*r['multi'][:,None]*r['center'][:,idx].astype(float)/temp
        score+=w*log_softmax(z,axis=1)/(.154+.1184)
    b=softmax(.30*np.log(p.clip(1.e-14))+.70*score,axis=1)
    c=[i for i,label in enumerate(l) if label not in ('glm-5.3','glm-5.3-flash','kimi-k3')]
    m=multi&np.isin(p.argmax(1),c);i=np.ix_(m,c);q=p.copy()
    q[i]=b[i]*p[i].sum(1,keepdims=True)/b[i].sum(1,keepdims=True).clip(1.e-15)
    assert np.isfinite(q).all() and np.allclose(q.sum(1),1)
    return q
def flash13(p,g,l,texts,root,tmp,left,meta):
    prior=p.copy();use=np.flatnonzero(np.asarray(g)>=0)
    try:
        if len(use)<2 or len(use)>6500 or left()<3600:
            meta['guard']=dict(state='empty' if len(use)<2 else 'budget',rows=len(use));return prior
        clear()
        program=tmp/'guard.py';program.write_text(GUARD_WORKER)
        src=tmp/'inputs13.json'
        src.write_text(json.dumps(dict(texts=[texts[i] for i in use],groups=np.asarray(g)[use].tolist())))
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PIP_NO_INDEX='1',OMP_NUM_THREADS='2')
        records={};hardware={}
        for tag in ['q14','phi']:
            if left()<300:raise TimeoutError(tag)
            dst=tmp/(tag+'-bc.npz')
            subprocess.run([sys.executable,'-u',str(program),tag,str(src),str(dst)],env=env,check=True,timeout=min(6600,left()-150))
            with np.load(dst) as d:records[tag]={k:d[k] for k in d.files}
            r=records[tag];hardware[tag]=dict(pairs=int(r['merged']),peak=r['peak'].tolist(),seconds=float(r['seconds']))
        q=prior.copy();q[use]=guarded(prior[use],l,records)
        meta['guard']=dict(state='applied',rows=len(use),hardware=hardware,changed=int((q.argmax(1)!=prior.argmax(1)).sum()))
        return q
    except Exception as exc:
        traceback.print_exc(limit=5)
        meta['guard']=dict(state='fallback',error=type(exc).__name__)
        return prior
