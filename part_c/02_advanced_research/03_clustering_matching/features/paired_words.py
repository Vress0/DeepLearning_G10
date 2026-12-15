"""Prompt-conditioned language profiles, fitted on the external pool alone."""
import re
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer

from external import POOL_SHA, masked


def pool_rows(path, official):
    if sha256(path.read_bytes()).hexdigest() != POOL_SHA:
        raise ValueError('Public pool digest mismatch')
    df = pd.read_parquet(path,columns=['model','prompt_id','text'])
    norm = df.text.str.casefold().str.replace(r'\W+','',regex=True)
    seen = {re.sub(r'\W+','',s.casefold()) for s in official}
    skip = df.loc[norm.isin(seen),'prompt_id']
    df = df.loc[~df.prompt_id.isin(skip) & ~norm.duplicated()]
    return df[df.groupby('prompt_id').model.transform('nunique')>1].reset_index(drop=True)


def paired_weights(x,authors,prompts,labels):
    """Observed counts versus the same-prompt mixture with equal rates per token."""
    a = pd.Index(labels).get_indexer(authors)
    g,unique = pd.factorize(pd.Series(prompts))
    if set(a)!=set(range(len(labels))) or len(g)!=len(a) or (g<0).any() or len(a)!=x.shape[0]:
        raise ValueError('Missing or unknown class, prompt, or row')
    rows = np.arange(len(a))
    one = np.ones(len(a),dtype=np.float32)
    owner = csr_matrix((one,(a,rows)),shape=(len(labels),len(rows)))
    group = csr_matrix((one,(g,rows)),shape=(len(unique),len(rows)))
    sizes = np.asarray(x.sum(axis=1)).ravel()
    total = group @ sizes
    share = sizes / total[g].clip(1)
    mixture = owner @ group.multiply(share[None,:]).T
    observed = (owner @ x).toarray()
    expected = (mixture @ (group @ x)).toarray()
    return np.log((observed + 1)/(expected + 1))


def paired_evidence(pool,texts,labels,view):
    if view=='words':
        vec = CountVectorizer(token_pattern=r'(?u)\w+|[^\s\w]', min_df=4,
                              lowercase=False, dtype=np.float32)
        train,query = pool.text,texts
    elif view=='phrases':
        vec = HashingVectorizer(ngram_range=(2,2),token_pattern=r'(?u)\w+|[^\s\w]',
                                n_features=2**19,alternate_sign=False,
                                norm=None,dtype=np.float32)
        train,query = pool.text,texts
    elif view=='syntax':
        vec = HashingVectorizer(ngram_range=(2,4),token_pattern=r'(?u)\w+|[^\s\w]',
                                n_features=2**17,alternate_sign=False,
                                norm=None,dtype=np.float32)
        train,query = map(masked,pool.text),map(masked,texts)
    else:
        raise ValueError('Unknown language profile')
    x = vec.fit_transform(train)
    weights = paired_weights(x,pool.model,pool.prompt_id,labels)
    test = vec.transform(query)
    return (test @ weights.T) / np.asarray(test.sum(1)).clip(1)
