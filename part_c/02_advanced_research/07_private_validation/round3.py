"""Matched controls for the G10 D component, fold-only metric learning and transfer."""
import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import TfidfTransformer
import study as s
from study import record,log
from round2 import features,cached
from pool import vectorizer
import torch
import torch.nn.functional as F
torch.set_num_threads(3)

def learn(x,kind,seed=42):
    y=s.y;out=np.zeros_like(s.baseline)
    for t,v in s.split:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        sc=StandardScaler().fit(x[t]);z=torch.tensor(sc.transform(x).clip(-6,6),dtype=torch.float32)
        labels=torch.tensor(y,dtype=torch.long)
        layer=torch.nn.Sequential(torch.nn.Linear(z.shape[1],96),torch.nn.LayerNorm(96),torch.nn.GELU(),torch.nn.Dropout(.15))
        head=torch.nn.Linear(96,18,bias=False)
        params=list(layer.parameters())+list(head.parameters())
        opt=torch.optim.AdamW(params,lr=.004,weight_decay=.04)
        ema=[w.detach().clone() for w in params]
        prompts=np.unique(s.groups[t])
        for epoch in range(12):
            rng.shuffle(prompts)
            for pos in range(0,len(prompts),8):
                ix=t[np.isin(s.groups[t],prompts[pos:pos+8])]
                h=layer(z[ix]);a=labels[ix]
                c=F.normalize(h)@F.normalize(head.weight).T
                yes=a[:,None].eq(a);diag=torch.eye(len(a),dtype=torch.bool)
                same=torch.tensor(s.groups[ix,None]==s.groups[ix])
                if kind=='arc':
                    c=c-F.one_hot(a,18)*.12
                pred=12*c
                loss=F.cross_entropy(pred,a)
                if kind in ('supcon','hard','triplet'):
                    sim=F.normalize(h)@F.normalize(h).T
                    if kind=='triplet':
                        pos_sim=sim.masked_fill(~yes|diag,2).amin(1)
                        neg_sim=sim.masked_fill(~same|diag,-2).amax(1)
                        loss=loss+.25*F.relu(.15+neg_sim-pos_sim).mean()
                    else:
                        pair=sim/.15+(same.float() if kind=='hard' else 0)
                        pos_mask=(yes&~diag).float()
                        loss=loss-.18*((pair.masked_fill(diag,-1e4).log_softmax(1)*pos_mask).sum(1)/pos_mask.sum(1).clamp_min(1)).mean()
                if kind=='rdrop':
                    pred2=12*F.normalize(layer(z[ix]))@F.normalize(head.weight).T
                    loss=.5*(loss+F.cross_entropy(pred2,a))+.15*((pred-pred2)*(pred.softmax(1)-pred2.softmax(1))).sum(1).mean()
                opt.zero_grad();loss.backward();opt.step()
                if kind=='ema':
                    with torch.no_grad():
                        for e,w in zip(ema,params):e.lerp_(w,.08)
        with torch.no_grad():
            if kind=='ema':
                for w,e in zip(params,ema):w.copy_(e)
            layer.eval();out[v]=(12*F.normalize(layer(z[v]))@F.normalize(head.weight).T).softmax(1).numpy()
    return out
def idf(mode):
    x=vectorizer('word').transform(s.txt)
    out=np.zeros_like(s.baseline)
    for t,v in s.split:
        tf=TfidfTransformer(sublinear_tf=True)
        if mode=='train':tf.fit(x[t])
        else:tf.idf_=np.load(s.P/'pool_word_all.npz')['idf']
        a,b=tf.transform(x[t]),tf.transform(x[v])
        model=SGDClassifier(loss='log_loss',alpha=8e-5,average=True,max_iter=28,tol=None,n_jobs=2,random_state=42).fit(a,s.y[t])
        out[v]=softmax(model.decision_function(b),1)
    return out

def run():
    s.setup();d=cached('C05');a=cached('N06');c=cached('C00')
    for j,w in enumerate([.05,.1,.2,.5]):
        record(f'D0{j}',f'V9 + D {w}',lambda:(1-w)*c+w*d,'C00','G10 D',params=str(w))
        record(f'D1{j}',f'N06 + D {w}',lambda:(1-w)*a+w*d,'N06','G10 D',params=str(w))
    record('D20','recall stack matched',lambda:s.sets(log(a),'strict'),'N06','G10 full panel')
    record('D21','matched stack + LoRA20',lambda:.8*cached('D20')+.2*cached('C02'),'D20','G10 full panel')
    record('D22','matched stack + D20',lambda:.8*cached('D20')+.2*d,'D20','G10 D')
    record('D23','equal G10 and matched stack',lambda:.5*c+.5*cached('D20'),'C00','G10 full panel')
    record('D24','G10 and stack pointwise',lambda:.5*cached('C03')+.5*a,'C03','G10 row')
    record('I00','fold word IDF',lambda:idf('train'),'T00',params='hash 2^18')
    record('I01','external word IDF',lambda:idf('external'),'I00',params='hash 2^18')
    z=np.column_stack(features())
    for j,k in enumerate(['base','supcon','hard','triplet','arc','rdrop','ema']):
        record(f'P0{j}',k,lambda:learn(z,k),'P00' if j else 'N06','G10 metric',params='12 epochs 8 prompts / batch')
    for i,k in enumerate([13,83]):
        record(f'P1{i}','seed '+str(k),lambda:learn(z,'base',k),'P00','G10 metric',params=str(k))
    record('P12','seed ensemble',lambda:sum(cached(k) for k in ['P00','P10','P11'])/3,'P00','G10 metric')
    record('P13','metric ensemble + recall',lambda:.5*cached('P12')+.5*a,'N06','G10 metric')
if __name__=='__main__':run()
