"""Batch inference. Only texts and scores are inputs, never test prompt IDs."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer


def infer_groups(texts):
    if len(texts) < 2:
        return np.arange(len(texts))
    try:
        x = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts)
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return np.arange(len(texts))
    distance = (x @ x.T).toarray()
    np.subtract(1, distance, out=distance)
    np.clip(distance, 0, 2, out=distance)
    tree = linkage(squareform(distance, checks=False), method='average')
    return fcluster(tree, t=0.90, criterion='distance')


def scale(scores):
    # Comparable units for SVM margins and log probabilities.
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True).clip(1e-6)


def votes(p3, external):
    if p3.shape != external.shape or not np.isfinite(external).all():
        raise ValueError('Invalid external scores')
    if not np.isfinite(p3).all() or np.any(p3 < 0) or not np.allclose(p3.sum(1), 1):
        raise ValueError('Invalid S3 distribution')
    base = np.log(p3.clip(1e-12))
    return {'S3': base, 'external': scale(external), 'blend': (scale(base) + scale(external)) / 2}


def soft_group(scores, groups):
    # Partial centering, then discount labels with strong support in OTHER rows.
    # Do not require any author to occur, or forbid duplicate predictions.
    result = scores.copy()
    for g in np.unique(groups):
        j = np.flatnonzero(groups == g)
        if not 2 <= len(j) <= scores.shape[1]:
            continue
        local = scores[j] - 0.6 * scores[j].mean(0)
        p = softmax(local, axis=1)
        result[j] = local - 0.6 * (p.sum(0) - p)
    return result
