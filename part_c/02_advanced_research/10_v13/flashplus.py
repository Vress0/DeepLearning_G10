"""Matched, provider-balanced character residuals on new verified panels. Sequester the synth, adisak and zeminglii sources."""
from family import *
from scipy.sparse import vstack
def extra():
 d=pd.read_csv(P/'assets/ntl-vertex-gemini-gen/passages.csv',dtype=str,keep_default_na=False)
 d=d[d.label.eq(d.model_version)].rename(columns={'label':'model'})
 return d.pivot_table(index='prompt_id',columns='model',values='text',aggfunc='first')[F].dropna()
def new_train():
 x,e=data()
 sources=[x[x.src.eq(src)&x.model.isin(F)].pivot_table(index='prompt_group',columns='model',values='text',aggfunc='first')[F].dropna() for src in ['c0nn1e','alperen5252525']]+[extra()]
 # Mask overlap at the topic level including near-copy 90-char substrings, not only exact duplicates.
 forbidden=list(e.text)+list(ds.txt)
 def stamps(t):
    t=t.casefold()
    return {key(t)[:150],*(t[i:i+90] for i in range(0,len(t)-89,30))}
 ban=set().union(*(stamps(t) for t in forbidden))
 fit=[];docs=[]
 for s in sources:
    same=s.map(lambda t:bool(stamps(t)&ban)).any(axis=1)
    valid=s.loc[~same];ban.update(set().union(*(stamps(t) for t in valid.values.ravel())))
    print('pairs',len(valid))
    fit.append(np.arange(len(valid)*2).reshape(-1,2)+len(docs));docs+=list(valid.values.ravel())
 assert len(set(docs))==len(docs)
 tests={'official':(ds.ids,ds.txt,ds.l[ds.y]),'external':(e.id.values,e.text.values,e.model.values)}
 for f,lab,ver,topic in [('ntl-synth-*/generations.csv','label','returned_model','pid'),('ntl-own-exact-*/passages.csv','model','model_seen','prompt_canon'),('name-that-llm-generated*/*.parquet','model','served_model','prompt_id')]:
    path=next((P/'assets').glob(f));t=pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path,dtype=str,keep_default_na=False)
    t=t[t[lab].isin(F)].copy();t=t[t[lab]==t[ver].str.split('/').str[-1]]
    if 'possible_reroute_to_gemini_3_8' in t:t=t[~t.possible_reroute_to_gemini_3_8]
    w=t.pivot_table(index=topic,columns=lab,values='text',aggfunc='first')[F].dropna()
    w=w.loc[~w.map(lambda z:bool(stamps(z)&ban)).any(axis=1)]
    if len(w)>2:tests[path.parent.name]=(np.repeat(w.index.astype(str),2),w.values.ravel(),np.tile(F,len(w)))
 res=[];acc=[]
 for view in ['surface','syntax','rhythm']:
    target=P/('flash-'+view+'.npz')
    if target.exists():continue
    if view=='surface':
        vec=TfidfVectorizer(ngram_range=(3,5),analyzer='char',min_df=60,sublinear_tf=True,max_features=30000)
    elif view=='syntax':
        vec=TfidfVectorizer(analyzer=features,min_df=15,sublinear_tf=True)
    else:
        vec=TfidfVectorizer(analyzer='char',ngram_range=(3,7),lowercase=False,min_df=35,max_features=30000,sublinear_tf=True)
    def trans(docs):
        if view!='rhythm':return docs
        return [re.sub(r'[a-zA-Z]+',lambda m:'W' if m[0][0].isupper() else '_',t) for t in docs]
    mat=vec.fit_transform(trans(docs));diff=[mat[i[:,1]]-mat[i[:,0]] for i in fit]
    m=vstack(diff);wt=np.concatenate([np.full(z.shape[0],m.shape[0]/(len(fit)*z.shape[0])) for z in diff])
    init=LogisticRegression(C=1.5,fit_intercept=False,solver='liblinear',max_iter=400).fit(vstack([m,-m]),np.repeat([1,0],len(docs)//2),sample_weight=np.tile(wt,2))
    coef=init.coef_[0];off=np.mean([(mat[f.ravel()]@coef).mean() for f in fit])
    payload=dict(vocab=vec.get_feature_names_out().astype(str),idf=vec.idf_,coef=coef,off=off)
    for tag,(idx,txt,labels) in tests.items():
        pred=vec.transform(trans(txt))@coef-off;payload[tag]=pred;payload[tag+'_ids']=np.asarray(idx,str);payload[tag+'_labels']=np.asarray(labels,str)
    np.savez_compressed(target,**payload);print(view,len(coef))
def check():
 ds.init();a,k,d,y,parts=external()
 heads={tag:np.load(P/f'flash-{tag}.npz') for tag in ['syntax','surface','rhythm']}
 results=[];direct=[];predictions={}
 for tag in [s[:-4] for s in heads['syntax'] if s.endswith('_ids')]:
    labels=heads['syntax'][tag+'_labels'];truth=(labels==F[1]).astype(int);use=np.isin(labels,F)
    batch={q:x[tag] for q,x in heads.items()}
    batch['combined']=sum(batch.values())/3
    for name,v in batch.items():
        direct.append([name,tag,use.sum(),balanced_accuracy_score(truth[use],v[use]>0),np.mean(np.diff(v.reshape(-1,2),axis=1)>0) if tag not in ['external','official'] else None])
 for key in ['calD','e11','scale','dev']:
    if key in ds.proxies:
        ix=np.arange(len(ds.y));p=ds.kapply(ds.pb(key,ix),ds.l,ds.z);g=ds.g;labels=ds.l;groups=ds.groups;truth=ds.y;ids=ds.ids;tag='official'
    elif key=='scale':p=k['post'];g=k['clusters'];labels=k['labels'];groups=d.ancestry_group_id.values;truth=y;ids=d.index;tag='external'
    else:
        ex=old('external11');g=ex['clusters'];p=restore(old('k-validation')['devdirect'],g);labels=ex['labels'];groups=ex['groups'];truth=ex['y'];ids=ex['ids'];tag='external'
    z=pd.Index(heads['syntax'][tag+'_ids']).get_indexer(ids);assert z.min()>=0
    batch={q:x[tag][z] for q,x in heads.items()};batch['combined']=sum(batch.values())/3
    for name,v in batch.items():
        sig=np.c_[-v/2,v/2];q=modify(p,labels,F,sig)
        predictions[key+name]=q
        for st,hg in [('pre',np.full(len(g),-1)),('final',g)]:
            results.append([key,name,st,*metrics(fusion.blend_batch(p,hg),fusion.blend_batch(q,hg),truth,groups)])
 np.savez_compressed(P/'plus.npz',**predictions)
 print(save('plus-held',direct,'view dataset n ba pair').pivot(index='dataset',columns='view',values='ba').round(3))
 print(save('plus',results,'key view stage '+met).pivot(index=['view','stage'],columns='key',values='delta_pp').round(3))
if __name__=='__main__':new_train();check()
