"""CPU-side ablations of prompt-relative ranks and nonlinear style models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from joint import scale
from relative_style import within_prompt


def rank_features(x, groups):
    """Relative ranks with two pseudo-observations shrinking small groups."""
    g = pd.Series(groups).to_numpy()
    if pd.isna(g).any():
        raise ValueError('Missing group ID')
    grouped = pd.DataFrame(x).groupby(g,sort=False)
    rank = grouped.rank(method='average').to_numpy()
    size = grouped.transform('size').to_numpy()[:,None]
    relative = (rank - (size + 1)/2) / (size + 2)
    return np.column_stack((within_prompt(x,g),relative))


def fit_cpu(x,y,groups,labels,trees=512):
    target = pd.Index(labels).get_indexer(y)
    if set(target) != set(range(len(labels))):
        raise ValueError('Missing or unknown training class')
    xx = rank_features(x,groups)
    scaler = StandardScaler().fit(xx)
    lr = LogisticRegression(C=.05,max_iter=500).fit(scaler.transform(xx).clip(-5,5),target)
    forest = ExtraTreesClassifier(n_estimators=trees,min_samples_leaf=2,
                                  random_state=414,n_jobs=4).fit(xx,target)
    return scaler,lr,forest


def score_cpu(models,x,groups,fallback):
    # Rows with insufficient evidence retain exactly the V5 logit vector.
    rank,tree = fallback.copy(),fallback.copy()
    choose = groups>=0
    if choose.any():
        scaler,lr,forest = models
        xx = rank_features(x[choose],groups[choose])
        rank[choose] = scale(lr.decision_function(scaler.transform(xx).clip(-5,5)))
        tree[choose] = scale(np.log(forest.predict_proba(xx).clip(1e-5)))
    return rank,tree
