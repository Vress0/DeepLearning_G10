"""Conditional morphology and skip features. Train on external prompt contrasts only."""
from common13 import *
import re,itertools
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS,CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from scipy import sparse
from scipy.special import softmax
from pool import key
from sklearn.metrics import balanced_accuracy_score
import diagnosis as ds, fusion
F=['gemini-3.7-flash','gemini-3.8-flash']
T=['gpt-5.6-sol','gpt-5.6-terra','gpt-5.6-luna']
def features(t):
    # Function-word dependencies, sentence position, internal capitalization and inflection.
    for s in re.split(r'(?<=[.!?])\s+|\n+',t):
        a=re.findall(r"[A-Za-z]+|\d+|[^\w\s]",s)
        if not a:continue
        def token(z):
            if not z.isalpha():return 'NUM' if z.isdigit() else z
            w=z.lower()
            if w in ENGLISH_STOP_WORDS:return w
            m=re.search(r'(tion|ness|able|ment|ous|ied|ing|ive|ity|ly|ed|es|al|er|s)$',w)
            return ('U' if z[0].isupper() else '_')+(m[1] if m else str(min(len(z)//3,5)))
        v=['<']+list(map(token,a))+['>']
        yield 'len'+str(min(len(a)//5,10))
        for i,w in enumerate(v):
            yield w
            if i+1<len(v):yield w+' '+v[i+1]
            if i+2<len(v):yield ' '.join(v[i:i+3])
            if w in ENGLISH_STOP_WORDS:
                yield str(min(i,4))+'pos'+w
                for j in range(i+2,min(i+6,len(v))):
                    if v[j] in ENGLISH_STOP_WORDS or not v[j][0].isalnum():yield w+str(j-i)+'~'+v[j]
def data():
    ds.init()
    ext=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False)
    x=pd.read_parquet(D/'v23.parquet')
    x=x[x.model.isin(F+T)&x.gen_served_model.ne('')&x.prompt_group.ne('')].copy()
    x['src']=x.source_dataset.str.split('/').str[0]
    ban=set(t.lower()[i:i+90] for t in [*ext.text,*ds.txt] for i in range(0,len(t)-89,30))
    hit=np.array([any(t.lower()[i:i+90] in ban for i in range(0,len(t)-89,30)) for t in x.text])
    x=x[~x.prompt_group.isin(x.prompt_group[hit])]
    return x,ext
def train(x,ext,c):
    group='flash' if c==F else 'gpt'
    sources=['c0nn1e','alperen5252525'] if c==F else ['willrice','arxitekton','alperen5252525']
    sets=[];full=[];loc=[]
    for src in sources:
        q=x[x.src.eq(src)&x.model.isin(c)]
        wide=q.pivot_table(index='prompt_group',columns='model',values='text',aggfunc='first')[c].dropna()
        v=wide.map(len)
        wide=wide[np.log(v.max(axis=1)/v.min(axis=1))<.36]
        assert len(wide)>80
        print(group,src,len(wide))
        o=np.arange(wide.size).reshape(wide.shape)+len(full)
        loc.append(o);full+=list(wide.values.ravel());sets+=list(wide.index)
    vec=CountVectorizer(analyzer=features,min_df=12,max_df=.998,dtype=np.float64)
    X=vec.fit_transform(full);idf=np.log((len(full)+1)/(np.asarray((X>0).sum(0)).ravel()+1))+1
    def tf(a):
        a.data=1+np.log(a.data);a.data*=idf[a.indices]
        return normalize(a)
    X=tf(X)
    targets={'official':(ds.ids,ds.txt,ds.l[ds.y]),'external':(ext.id.to_numpy(str),ext.text,ext.model.to_numpy(str))}
    evalsets=['willrice','lxdlxdlxd','davidpiln'] if c==F else ['pardheev','zbigniewkirchner','abhinavsaipodugu']
    for src in evalsets:
        part=x[x.src.eq(src)&x.model.isin(c)&~x.prompt_group.isin(sets)]
        if part.model.nunique()!=len(c):continue
        wide=part.pivot_table(index='prompt_group',columns='model',values='text',aggfunc='first')[c].dropna()
        if len(wide)<8:continue
        targets[src]=(np.asarray([str(i)+'_'+w for i in wide.index for w in c]),wide.values.ravel(),np.tile(c,len(wide)))
    matrices={tag:tf(vec.transform(v[1])) for tag,v in targets.items()}
    arr=dict(vocab=vec.get_feature_names_out().astype(str),idf=idf,classes=c)
    results=[]
    for mode in ['all','stable']:
        coef=np.zeros((len(c),X.shape[1]));bias=np.zeros(len(c))
        for a,b in itertools.combinations(range(len(c)),2):
            parts=[X[i[:,b]]-X[i[:,a]] for i in loc]
            d=sparse.vstack(parts)
            ratios=np.stack([np.asarray(p.sum(0)).ravel()/np.sqrt(np.asarray(p.power(2).sum(0)).ravel()+1e-6) for p in parts])
            keep=np.ones(X.shape[1],bool) if mode=='all' else (np.abs(np.sign(ratios).sum(0))==len(parts))&(np.abs(ratios).min(0)>.5)
            print(mode,a,b,keep.sum());assert keep.any()
            w=np.concatenate([np.full(p.shape[0],d.shape[0]/len(parts)/p.shape[0]) for p in parts])
            reg=LogisticRegression(C=1,fit_intercept=False,max_iter=250,solver='liblinear').fit(sparse.vstack([d,-d])[:,keep],np.repeat([1,0],len(w)),sample_weight=np.tile(w,2))
            wv=np.zeros(X.shape[1]);wv[keep]=reg.coef_[0]
            off=np.mean([np.mean(X[i.ravel()]@wv) for i in loc])
            coef[b]+=wv/len(c);coef[a]-=wv/len(c)
            bias[b]-=off/len(c);bias[a]+=off/len(c)
        arr[mode+'_coef']=coef;arr[mode+'_bias']=bias
        for tag,(ids,txt,y) in targets.items():
            score=matrices[tag]@coef.T+bias;sub=np.isin(y,c);pred=np.asarray(c)[score.argmax(1)]
            arr[tag+'_ids']=ids;arr[tag+'_'+mode]=score
            results.append([group,mode,tag,sub.sum(),balanced_accuracy_score(y[sub],pred[sub])])
    np.savez_compressed(P/(group+'-head.npz'),**arr)
    return results
if __name__=='__main__':
 x,e=data();out=[]
 for c in [F,T]:out.extend(train(x,e,c))
 print(save('style-held',out,'family mode source n group_BA').to_string(index=False))
