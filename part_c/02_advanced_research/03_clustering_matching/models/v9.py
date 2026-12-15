"""V9. Only train texts fit IDF. Character agreement can split but never merge word groups."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from relative_style import reliable_groups
from matching import match_scores


def _v9_hasher(chars):
    args = (dict(analyzer='char_wb', ngram_range=(4, 4), dtype=np.float32)
            if chars else dict(analyzer='word',stop_words='english'))
    return HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,**args)


def _v9_tree(sim,cutoff):
    if len(sim)<2:
        return np.arange(len(sim))
    dist=1-np.clip(sim,0.,1.)
    return fcluster(linkage(squareform(dist,checks=False),method='average'),
                    t=1-cutoff,criterion='distance')


def fit_v9_views(train_texts,train_prompts,confirm_chars=True):
    """Calibrate the character threshold from different-prompt training pairs only."""
    prompts=np.asarray(train_prompts)
    if len(train_texts)!=len(prompts) or len(np.unique(prompts))<2:
        raise ValueError('Need aligned training texts from multiple prompts')
    w,c=_v9_hasher(False),_v9_hasher(True)
    word_idf=TfidfTransformer(sublinear_tf=True).fit(w.transform(train_texts))
    if not confirm_chars:
        return word_idf,None,None
    char_idf=TfidfTransformer(sublinear_tf=True)
    matrix=char_idf.fit_transform(c.transform(train_texts))
    sim=(matrix @ matrix.T).toarray()
    negative=sim[np.triu(prompts[:,None]!=prompts[None,:],1)]
    # Fixed tail probability, no search over validation data or leaderboard scores.
    cutoff=float(np.quantile(negative,.999))
    return word_idf,char_idf,max(cutoff,1.e-6)


def transform_v9(views,texts):
    word_idf,char_idf,_=views
    return (word_idf.transform(_v9_hasher(False).transform(texts)),
            None if char_idf is None else char_idf.transform(_v9_hasher(True).transform(texts)))


def v9_partition(word,char,cutoff,classes):
    """One preliminary partition and one corroborated partition, in the same row order."""
    if classes<2 or ((char is None)!=(cutoff is None)):
        raise ValueError('Invalid group input')
    if char is not None and (word.shape[0]!=char.shape[0] or not 0<cutoff<=1):
        raise ValueError('Invalid group input')
    raw=_v9_tree((word @ word.T).toarray(),.10)
    provisional=reliable_groups(word,raw,classes)
    if char is None:
        return provisional,provisional.copy()
    agreed=np.full(len(raw),-1,dtype=int)
    for group in np.unique(provisional[provisional>=0]):
        idx=np.flatnonzero(provisional==group)
        x=char[idx]
        sim=(x @ x.T).toarray()
        sub=_v9_tree(sim,cutoff)
        for code in np.unique(sub):
            members=np.flatnonzero(sub==code)
            if len(members)<2:
                continue
            # Every retained article must have direct character support from a peer.
            local=sim[np.ix_(members,members)].copy()
            np.fill_diagonal(local,0.)
            keep=idx[members[local.max(axis=1)>=cutoff]]
            if len(keep)>1:
                agreed[keep]=keep[0]
    return provisional,agreed


def v9_evidence(texts,word,char,cutoff,classes):
    # Collapse verbatim copies before clustering. Each original article keeps its own
    # score. Aggregation of identical rows happens once, before relative centering.
    _,first,inverse=np.unique(np.asarray(texts,dtype=str),return_index=True,return_inverse=True)
    inverse=inverse.ravel()
    initial,agreed=v9_partition(word[first],None if char is None else char[first],cutoff,classes)
    return first,inverse,initial,agreed


def v9_match(models,x,base,first,inverse,groups):
    if len(inverse)==len(first):
        return match_scores(models,x[first],base[first],groups)[inverse]
    # For repeated texts, each distinct article has one vote in the message passing.
    def unique_mean(a):
        sums=np.zeros((len(first),a.shape[1]),dtype=np.float64)
        np.add.at(sums,inverse,a)
        return sums/np.bincount(inverse)[:,None]
    return match_scores(models,unique_mean(x),unique_mean(base),groups)[inverse]


def predict_v9(models,x,base,texts,views,use_groups=True):
    if len(texts)!=len(x) or len(base)!=len(x):
        raise ValueError('Article and prediction lengths differ')
    if not use_groups or len(texts)<2:
        return match_scores(models,x,base,np.full(len(x),-1,dtype=int))
    word,char=transform_v9(views,texts)
    first,inverse,_,agreed=v9_evidence(texts,word,char,views[2],base.shape[1])
    return v9_match(models,x,base,first,inverse,agreed)
