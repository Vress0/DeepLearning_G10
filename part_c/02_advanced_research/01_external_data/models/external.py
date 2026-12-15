"""Independent public-pool text classifier. No official labels enter this fit."""
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS, HashingVectorizer, TfidfTransformer,
)
from sklearn.linear_model import SGDClassifier

POOL_SHA = '4ae4f9b5ead5af3471e6f1e103e1b3add2af170d924a83d2c74ac7a8646489dc'
VIEWS = [('word', (1, 2), 17), ('char', (3, 5), 18),
         ('shape', (3, 6), 15), ('function', (2, 4), 16)]


def masked(s):
    return ' '.join(w if w in ENGLISH_STOP_WORDS or not w.isalnum() else '_'
                    for w in re.findall(r'\w+|[^\s\w]', s.lower()))


def counts(texts, name, span, bits):
    if name == 'function':
        texts = map(masked, texts)
    if name == 'shape':
        texts = (re.sub(r'[A-Za-z]+', 'x', s) for s in texts)
    vec = HashingVectorizer(
        n_features=2**bits, analyzer='char' if name in ('shape', 'char') else 'word',
        token_pattern=r'(?u)\w+|[^\s\w]' if name in ('word', 'function') else None,
        ngram_range=span, alternate_sign=False, norm=None, dtype=np.float32,
    )
    return vec.transform(texts)


def features(texts, state, fit=False):
    blocks = []
    for name, span, bits in VIEWS:
        X = counts(texts, name, span, bits)
        tf = TfidfTransformer(sublinear_tf=True)
        if fit:
            tf.fit(X)
            state[name] = tf.idf_
        else:
            tf.idf_ = state[name]
        blocks.append(tf.transform(X, copy=False))
    return hstack(blocks, format='csr') * 0.5


def predict_external(texts, state, labels):
    if set(labels) != set(state['labels']):
        raise ValueError('External label set mismatch')
    order = [list(state['labels']).index(s) for s in labels]
    return (features(texts, state) @ state['weights'].T + state['bias'])[:, order]


def make_classifier():
    return SGDClassifier(loss='hinge', alpha=0.00002, max_iter=18, tol=None,
                        average=True, random_state=42, class_weight='balanced', n_jobs=2)


def fit_external(path, official, output):
    import pyarrow.parquet as pq
    from time import monotonic
    start = monotonic()
    if sha256(path.read_bytes()).hexdigest() != POOL_SHA:
        raise ValueError('Expected prvsiyan/ntl-public-in-style-pool-v1, pool_v1.parquet')
    df = pq.read_table(path, columns=['prompt_id', 'text', 'model']).to_pandas()
    # Drop entire external groups if any normalized text matches an official one.
    def key(text):
        return re.sub(r'\W+', '', text.casefold())
    seen = set(map(key, official))
    norm = df.text.map(key)
    bad = df.loc[norm.isin(seen), 'prompt_id']
    df = df.loc[~df.prompt_id.isin(bad) & ~norm.duplicated()]
    print('External rows', len(df), 'matching rows', len(bad), flush=True)
    state = {}
    X = features(df.text.tolist(), state, fit=True)
    print('Features', X.shape, X.nnz, round(monotonic()-start, 1), flush=True)
    clf = make_classifier()
    clf.fit(X, df.model.to_numpy())
    np.savez_compressed(output, **state, labels=clf.classes_.astype(str),
                        weights=clf.coef_, bias=clf.intercept_)
    print('Fit and saved in', round(monotonic()-start, 1), 's')


if __name__ == '__main__':
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument('pool', type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[2]
    (base / 'local').mkdir(exist_ok=True)
    fit_external(args.pool, pd.read_csv(base.parent / 'name-that-llm/train.csv').text,
          base / 'local/g10_external.npz')
