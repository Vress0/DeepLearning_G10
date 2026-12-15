"""V4: public word usage, prompt-relative style and soft class capacity."""
from hashlib import sha256
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from external import POOL_SHA
from joint import scale


def style_lengths(text):
    words = text.split()
    sentences = re.split(r'[.!?]+\s+', text)
    n = max(1, len(words))
    return [len(text), len(words), len(sentences), len(text) / n,
            len(words) / len(sentences), len(set(words)) / n,
            len(sentences[0]), len(sentences[-1])]


def word_tokens(text):
    for sentence in re.split(r'[.!?]+\s+', text):
        yield '<s>'
        yield from re.findall(r'[a-zA-Z]+|[^\w\s]', sentence.lower())
        yield '</s>'


def word_evidence(pool, texts, labels):
    """Smoothed model vs independence log count ratios, averaged per known token."""
    vec = CountVectorizer(tokenizer=word_tokens, token_pattern=None, min_df=4,
                          lowercase=False, dtype=np.float32)
    model_id = pd.Index(labels).get_indexer(pool.model)
    if set(model_id) != set(range(len(labels))):
        raise ValueError('Public pool and official label sets disagree')
    membership = csr_matrix((np.ones(len(pool)), (model_id, np.arange(len(pool)))),
                            shape=(len(labels), len(pool)))
    observed = (membership @ vec.fit_transform(pool.text)).toarray()
    expected = (observed.sum(1, keepdims=True) / observed.sum()) * observed.sum(0)
    weight = np.log((observed + 1) / (expected + 1))
    x = vec.transform(texts)
    return (x @ weight.T) / np.asarray(x.sum(1)).clip(1)


def style_inputs(path, official_train, texts, margins, labels):
    if sha256(path.read_bytes()).hexdigest() != POOL_SHA:
        raise ValueError('Expected pool_v1.parquet')
    pool = pd.read_parquet(path, columns=['prompt_id', 'text', 'model'])
    norm = pool.text.str.casefold().str.replace(r'\W+', '', regex=True)
    seen = {re.sub(r'\W+', '', s.casefold()) for s in official_train}
    bad = pool.loc[norm.isin(seen), 'prompt_id']
    pool = pool.loc[~pool.prompt_id.isin(bad) & ~norm.duplicated()]
    lengths = np.asarray([style_lengths(s) for s in texts])
    return np.column_stack((margins, lengths, word_evidence(pool, texts, labels)))


def within_prompt(x, groups):
    delta = np.zeros_like(x, dtype=float)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        delta[rows] = x[rows] - x[rows].mean(0)
    return np.column_stack((x, delta))


def content_vectors(texts):
    try:
        return TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts)
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return csr_matrix((len(texts), 1))


def reliable_groups(vectors, groups, classes):
    """Leave weakly supported rows independent. Do not force a full group."""
    result = np.full(len(groups), -1, dtype=int)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if not 2 <= len(idx) <= classes:
            continue
        sims = (vectors[idx] @ vectors[idx].T).toarray()
        np.fill_diagonal(sims, 0.)
        keep = idx[sims.sum(1) / (len(idx) - 1) >= .10]
        if len(keep) >= 2:
            result[keep] = idx[0]
    return result


def soft_capacity(scores, groups):
    """Discount columns carrying over one expected vote, allowing duplicates."""
    result = softmax(scores * 2.5, axis=1)
    for group in np.unique(groups):
        if group < 0:
            continue
        rows = np.flatnonzero(groups == group)
        p = result[rows]
        for _ in range(6):
            p /= p.sum(0).clip(1) ** .8
            p /= p.sum(1, keepdims=True)
        result[rows] = p
    return result


def fit_style(x, y, prompts, labels):
    target = pd.Index(labels).get_indexer(y)
    if set(target) != set(range(len(labels))):
        raise ValueError('Missing or unknown training class')

    def fit(matrix):
        scaler = StandardScaler().fit(matrix)
        model = LogisticRegression(C=.1, max_iter=500)
        model.fit(scaler.transform(matrix).clip(-5, 5), target)
        return scaler, model

    return fit(x), fit(within_prompt(x, prompts))


def style_scores(models, x, base, vectors, groups):
    def blend(pair, matrix, baseline):
        scaler, model = pair
        logits = model.decision_function(scaler.transform(matrix).clip(-5, 5))
        return (baseline + scale(logits)) / 2

    plain = blend(models[0], x, base)
    if groups is None:
        return plain
    trusted = reliable_groups(vectors, groups, base.shape[1])
    use = trusted >= 0
    if np.any(use):
        plain[use] = blend(models[1], within_prompt(x[use], trusted[use]), base[use])
    return soft_capacity(plain, trusted)
