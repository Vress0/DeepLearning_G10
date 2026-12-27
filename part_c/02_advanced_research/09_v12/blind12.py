"""Pair routing uses scores alone. A rejected comparison returns original probabilities."""
import numpy as np
from scipy.special import softmax
GPT4=['gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra']
def change(p,rows,c,z):
 q=p.copy()
 if len(rows):
    sub=np.ix_(rows,c)
    q[sub]=p[sub].sum(1,keepdims=True)*softmax(z,axis=1)
 return q
def clm_update(p,labels,lp,weight=.6,scope='top'):
 c=[list(labels).index(u) for u in GPT4]
 take=np.isfinite(lp).all(1)&np.isin(p.argmax(1),c)
 if scope=='mass':take=np.isfinite(lp).all(1)&(p[:,c].sum(1)>.20)
 if scope=='pair':take&=np.isin(np.argsort(-p,1)[:,1],c)
 i=np.flatnonzero(take);x=np.ix_(i,c)
 z=np.log(np.maximum(p[x],1e-14))+weight*np.log(lp[i]+1e-9)
 return change(p,i,c,z)
def punctuation(texts,labels):
 m=np.ones((len(texts),len(labels)),bool)
 for j,label in enumerate(labels):
    if label not in ['claude-opus-4-6','claude-opus-5','glm-5.3','glm-5.3-flash']:m[:,j]&=[' — ' not in t for t in texts]
    if label.startswith('gemini-'):m[:,j]&=['—' not in t for t in texts]
    if label.startswith(('claude-','glm-')):m[:,j]&=[not any(a in t for a in '’‘“”') for t in texts]
 return m
def penalty(p,m,w):
 q=p*np.where(m,1,w)
 return q/q.sum(1,keepdims=True)
