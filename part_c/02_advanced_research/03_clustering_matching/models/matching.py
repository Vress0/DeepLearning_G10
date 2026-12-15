"""Soft assignment by approximate marginal inference within each text cluster."""
import numpy as np
from scipy.special import softmax

from joint import infer_groups
from relative_style import content_vectors, reliable_groups, within_prompt
from v7 import cluster_v7, style_logits


def match_probabilities(scores, groups, exempt=.01, steps=20):
    """One slot per class, plus a chance for each row to ignore slots.

    A row either selects a reserved slot c with mass (1-exempt)*p[c], or
    takes an unrestricted label with mass exempt*p[c]. The latter allows
    repeat labels. Sum-product messages on this loopy graph are approximate.
    """
    if not 0 < exempt <= 1 or steps < 1:
        raise ValueError('Invalid matching settings')
    p = softmax(np.asarray(scores,dtype=float)*2.5,axis=1)
    groups = np.asarray(groups)
    if groups.shape != (len(p),) or not np.isfinite(p).all():
        raise ValueError('Invalid group or score array')
    out = p.copy()
    for code in np.unique(groups[groups>=0]):
        idx = np.flatnonzero(groups==code)
        if not 2 <= len(idx) <= p.shape[1]:
            continue
        weights = p[idx]*(1-exempt)
        available = np.ones_like(weights)
        for _ in range(steps):
            incoming = weights*available
            alternatives = (incoming.sum(1,keepdims=True)-incoming).clip(0)
            request = weights/(exempt+alternatives)
            competition = (request.sum(0,keepdims=True)-request).clip(0)
            available = .5*available+.5/(1+competition)
        posterior = p[idx]*(exempt+(1-exempt)*available)
        out[idx] = posterior/posterior.sum(1,keepdims=True)
    return out


def group_logits(models,x,groups):
    raw = style_logits(models[0],x)
    keep = groups>=0
    if keep.any():
        raw[keep] = style_logits(models[1],within_prompt(x[keep],groups[keep]))
    return raw


def match_scores(models,x,base,groups):
    return match_probabilities((group_logits(models,x,groups)+base)/2,groups)


def dual_match(models,x,base,texts,use_groups=True):
    if not use_groups:
        return match_scores(models,x,base,np.full(len(texts),-1,dtype=int))
    old = reliable_groups(content_vectors(texts),infer_groups(texts),base.shape[1])
    new = cluster_v7(texts)
    return (match_scores(models,x,base,old)+match_scores(models,x,base,new))/2
