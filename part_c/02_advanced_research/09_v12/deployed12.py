# Credit: Siddhant Rajhans's Apache 2.0 PB features, LumiBee's CC0 spec,
# the 0.754 notebook line and e11b for the hybrid likelihood comparison.
def update115(p,old,texts,root,ig,jf,ga,fb,aligned,labels,meta):
    start=time.monotonic()
    fn=token_summary(root)
    path=locate(root,'pb_train_int4_d9.parquet',('/name-that-llm-pipeline-code/',))
    need(file_digest(path)=='472a3a7bcadb09ba1e8415bf079cbe863a6a6752511c3efbf8fc7e967549a933','PB archive changed')
    tr=pd.read_csv(locate(root,'train.csv',('/name-that-llm/',)),dtype=str,usecols=['id','model'])
    ft=pd.read_parquet(path).set_index('id')
    need(ft.index.is_unique and tr.id.is_unique and len(tr)==2699 and set(tr.id)==set(ft.index),'training IDs')
    need(set(tr.model)==set(labels) and set(ft.columns)==set(fn.NAMES) and len(fn.NAMES)==115,'labels or features')
    x=ft.loc[tr.id,list(fn.NAMES)].to_numpy(np.float64)
    fitting=['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3', 'qwen3.8-max']
    y=tr.model.map(fitting.index).to_numpy(int)
    g={int(i):a for i,a in zip(ig,ga)};f={int(i):a for i,a in zip(jf,fb)}
    test=[]
    for i in aligned:
        u,v=g[i],f[i];n=span(u)
        need(n==span(v) and 4<=n<=512,'token alignment')
        test.append(fn.features(v[:n,:4],u[:n,:4],len(texts[i]),512))
    test=np.asarray(test)
    need(test.shape==(len(aligned),115) and np.isfinite(test).all() and np.isfinite(x).all(),'invalid PB inputs')
    ll=pbhead(x,y,test)[:,[fitting.index(c) for c in labels]]
    cand=hybrid(p,labels,aligned,ll)
    need(np.isfinite(cand).all() and np.allclose(cand.sum(1),1),'posterior validation')
    meta['pb115']=dict(rows=len(aligned),seconds=time.monotonic()-start,changed=int((old[aligned].argmax(1)!=cand[aligned].argmax(1)).sum()))
    return cand
