"""V7 experiments. Only text and classifier scores are available at prediction time."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from joint import scale
from relative_style import within_prompt, soft_capacity, fit_style


def cluster_v7(texts):
    # Reduce the effect of incidental vocabulary and join texts by shared topic terms.
    # Do not require any specific number of groups or members.
    n = len(texts)
    if n < 2:
        return np.full(n, -1, dtype=int)
    try:
        x = TfidfVectorizer(stop_words='english', sublinear_tf=True,
                            min_df=2, max_df=max(2, int(.25*n))).fit_transform(texts)
    except ValueError as e:
        if 'empty vocabulary' in str(e) or 'After pruning' in str(e):
            return np.full(n, -1, dtype=int)
        raise
    sim = (x @ x.T).toarray()
    dist = np.clip(1-sim, 0, 1)
    g = fcluster(linkage(squareform(dist, checks=False), method='average'), t=.90, criterion='distance')
    groups = np.full(n, -1, dtype=int)
    for code in np.unique(g):
        idx = np.flatnonzero(g == code)
        if not 2 <= len(idx) <= 18:
            continue
        s = sim[np.ix_(idx,idx)].copy()
        np.fill_diagonal(s,0.)
        keep = idx[s.mean(1)*len(idx)/(len(idx)-1) >= .08]
        if len(keep) >= 2:
            groups[keep] = idx[0]
    return groups


def style_logits(pair, x):
    scaler, clf = pair
    return scale(clf.decision_function(scaler.transform(x).clip(-5, 5)))


def calibrators(x, y, prompts, labels):
    # Cross-fit on training prompts only. Do not calibrate against S3's stored
    # OOF probabilities: those inner-fold models might have seen outer labels.
    oof = np.zeros((2,len(y),len(labels)))
    for a,b in GroupKFold(4).split(x,y,prompts):
        fits = fit_style(x[a],y[a],prompts[a],labels)
        oof[0,b] = style_logits(fits[0],x[b])
        oof[1,b] = style_logits(fits[1],within_prompt(x[b],prompts[b]))
    yi = np.array([list(labels).index(v) for v in y])
    return [LogisticRegression(C=.03, max_iter=500).fit(s,yi) for s in oof]


def scores_v7(models, cal, x, base, groups):
    trusted = groups >= 0
    raw = style_logits(models[0],x)
    if trusted.any():
        raw[trusted] = style_logits(models[1],within_prompt(x[trusted],groups[trusted]))
    if cal is not None:
        corrected = scale(cal[0].decision_function(raw))
        if trusted.any():
            corrected[trusted] = scale(cal[1].decision_function(raw[trusted]))
        raw = (raw + corrected)/2
    return soft_capacity((raw+base)/2, groups)
