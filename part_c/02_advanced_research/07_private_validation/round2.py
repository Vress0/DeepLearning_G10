"""Sparse validation panels, supervised transfer, nested stacking and controls."""
import time,json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score as ba
import study as s
from study import record,log,O,OUT,fit_v9_views,transform_v9,v9_evidence

def cached(name):
    with np.load(O/(name+'.npz')) as x:
        assert np.array_equal(x['ids'],s.data.id) and np.array_equal(x['labels'],s.labels)
        return x['p']
def panels(groups,k):
    rng=np.random.default_rng(42)
    position=np.empty(len(groups),int)
    for g in np.unique(groups):
        loc=np.flatnonzero(groups==g)
        position[loc]=rng.permutation(len(loc))//k
    return [np.flatnonzero(position==j) for j in np.unique(position)]

def stress():
    if (OUT/'stress.csv').exists() and (O/'S18c.npz').exists():return
    metrics=[]
    words=[transform_v9(fit_v9_views(s.txt[t],s.groups[t],False),s.txt[v])[0] for t,v in s.split]
    for k in [1,2,3,6,9,18]:
        for tag,parent,mode in [('a','C03','strict'),('b','R07','strict'),('c','R07','sink')]:
            start=time.monotonic();p=cached(parent);q=np.zeros_like(p)
            count=tp=fp=total=0
            for (_,v),w in zip(s.split,words):
                for loc in panels(s.groups[v],k):
                    r=v[loc]
                    _,inverse,_,keep=v9_evidence(s.txt[r],w[loc],None,None,18)
                    g=keep[inverse]
                    q[r]=s.adjust(log(p[r]),g,mode)
                    # Evaluation only, never pass ground truth to adjust().
                    count+=(g>=0).sum()
                    same=np.triu(s.groups[r,None]==s.groups[r],1)
                    est=np.triu((g[:,None]==g)&(g>=0),1)
                    tp+=(same&est).sum();fp+=(~same&est).sum();total+=same.sum()
            id=f'S{k:02d}'+tag
            record(id,parent+' '+mode+' k='+str(k),lambda:q,parent,'stress '+('proxy' if tag!='a' else 'G10'),params='partition seed=42',cost=time.monotonic()-start)
            metrics.append(dict(id=id,k=k,coverage=count/len(p),pair_precision=tp/max(tp+fp,1),pair_recall=tp/max(total,1),tp=tp,fp=fp,pairs=total,BA=ba(s.y,q.argmax(1))))
    pd.DataFrame(metrics).to_csv(OUT/'stress.csv',index=False)

def stackfit(z,y,t,v,c=.05):
    scale=StandardScaler().fit(z[t])
    a,b=scale.transform(z[t]),scale.transform(z[v])
    clf=LogisticRegression(C=c,max_iter=800,random_state=42).fit(a,y[t])
    return clf.predict_proba(b)

def features():
    def get(name):return s.table(next(s.A.glob(name))).to_numpy(float)
    ext=np.column_stack([log(cached('X00')),log(cached('X04'))])
    ext-=ext.mean(axis=1,keepdims=True)
    px=np.column_stack([get('glm53*/features_384.csv'),get('ntl-reference*/q3_4b_features.csv'),get('ntl-reference*/q3_8b_features.csv')])
    return [ext,px,np.column_stack((s.ds.blocks['122'],s.ds.blocks['R']))]

def nested(xs):
    if (O/'N06.npz').exists() and (OUT/'nested.csv').exists():return
    outputs=[np.zeros_like(s.baseline) for i in range(7)]
    records=[];start=time.monotonic()
    for fold,(t,v) in enumerate(s.split):
        inner=np.zeros((len(t),3,18));seen=np.zeros(len(t),int)
        for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
            assert not set(s.groups[t[a]])&set(s.groups[t[b]])
            for j,x in enumerate(xs):inner[b,j]=stackfit(x,s.y,t[a],t[b])
            seen[b]+=1
        assert (seen==1).all()
        outer=np.stack([stackfit(x,s.y,t,v) for x in xs],1)
        for i in range(3):outputs[i][v]=outer[:,i]
        outputs[3][v]=outer.mean(1)
        choices=[]
        for i in range(6):
            for j in range(6-i):
                w=np.array([5-i-j,i,j])/5
                choices.append((ba(s.y[t],(log(inner)*w[None,:,None]).sum(1).argmax(1)),w))
        val,w=max(choices,key=lambda a:a[0])
        raw=(log(outer)*w[None,:,None]).sum(1)
        outputs[4][v]=softmax(raw,axis=1)
        meta=LogisticRegression(C=.007,max_iter=4000,random_state=42).fit(log(inner).reshape(len(t),-1),s.y[t])
        outputs[5][v]=meta.predict_proba(log(outer).reshape(len(v),-1))
        recalls=np.stack([(np.sum(inner[s.y[t]==c].argmax(2)==c,axis=0)+4)/(np.sum(s.y[t]==c)+8) for c in range(18)],1)
        outputs[6][v]=softmax((log(outer)*softmax(6*recalls,0)).sum(1),1)
        records.append(dict(fold=fold,inner_BA=val,external=w[0],likelihood=w[1],style=w[2],outer_BA=ba(s.y[v],raw.argmax(1))))
    duration=time.monotonic()-start
    for i,title in enumerate(['external twin LR','likelihood LR','style + frozen LR','mean probability','nested log mixture','inner OOF stacking','inner recall weighting']):
        record(f'N0{i}',title,lambda:outputs[i],'X09' if i<4 else 'N03','G10 nested',params='outer5 inner3 shared cost, C=.05',priority='A',cost=duration)
    pd.DataFrame(records).to_csv(OUT/'nested.csv',index=False)

def specialists(x):
    p=cached('N04').copy()
    for names in [('gemini-3.7-flash','gemini-3.8-flash'),('glm-5.3','glm-5.3-flash','claude-fable-5'),('gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra')]:
        col=np.sort([np.flatnonzero(s.labels==c)[0] for c in names])
        for t,v in s.split:
            a=t[np.isin(s.y[t],col)]
            local=stackfit(x,s.y,a,v,.005)
            ix=np.ix_(v,col)
            p[ix]=.6*p[ix]+.4*local*p[ix].sum(1,keepdims=True)
    return p
def proto(x,center):
    p=np.zeros_like(s.baseline)
    for t,v in s.split:
        h=StandardScaler().fit(x[t])
        a=h.transform(x[t]);b=h.transform(x[v])
        if center:
            for k in np.unique(s.groups[t]):
                r=s.groups[t]==k
                a[r]-=a[r].mean(0)
        centroid=normalize(np.stack([a[s.y[t]==c].mean(0) for c in range(18)]))
        p[v]=softmax(8*normalize(b)@centroid.T,1)
    return p

def additional():
    x=features();z=np.column_stack(x)
    nested(x)
    record('N07','family mass-preserving reranker',lambda:specialists(z),'N04','exploratory',params='three families 40%')
    record('N08','cosine prototypes',lambda:proto(z,False),'N00')
    record('N09','prompt-centered train prototypes',lambda:proto(z,True),'N08')
    for i,seed in enumerate((13,42,83)):
        cv=list(GroupKFold(5,shuffle=True,random_state=seed).split(s.y,groups=s.groups))
        for t,v in cv:assert not set(s.groups[t])&set(s.groups[v])
        record('F0'+str(i),'repeat split '+str(seed),lambda:s.dense(x[0],cv),'N00','other split',params=str(seed))
        def null():
            out=np.zeros_like(s.baseline);rng=np.random.default_rng(seed)
            for t,v in s.split:
                yy=s.y.copy();yy[t]=rng.permutation(yy[t]);out[v]=stackfit(x[0],yy,t,v)
            return out
        record('Z0'+str(i),'train permutation '+str(seed),null,'N00','null',params=str(seed),priority='D')
    for j,name in enumerate(['mistral7b','olmo2_7b']):
        d=s.table(next(s.A.glob('ntl-oof-mistral*/oof_'+name+'.csv')))
        assert np.array_equal(d.prompt_id,s.groups) and d.groupby('prompt_id').fold.nunique().max()==1
        p=d[s.labels].to_numpy();p/=p.sum(1,keepdims=True)
        record('A0'+str(j),name,lambda:p,'R07','other public proxy')
        record('A0'+str(j+2),'R07 plus '+name,lambda:softmax(log(cached('R07'))+.1*log(p.clip(1e-5)),1),'R07','mixed public proxy')
if __name__=='__main__':
    s.setup()
    stress()
    additional()
