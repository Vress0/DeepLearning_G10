"""Offline invariants of V4. No trained weights or downloads needed."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from relative_style import (content_vectors, fit_style, reliable_groups, soft_capacity,
                            style_lengths, style_scores, within_prompt, word_evidence)


def test_word_usage_order_and_batch_independence():
    pool = pd.DataFrame({'model': ['a'] * 5 + ['b'] * 5,
                         'text': ['Red apple.'] * 5 + ['Blue berry.'] * 5})
    z = word_evidence(pool, ['Red apple.', 'Blue berry.', ''], ['b', 'a'])
    assert z[:2].argmax(1).tolist() == [1, 0]
    assert np.isfinite(z).all() and np.isfinite(style_lengths('')).all()
    np.testing.assert_allclose(z[0], word_evidence(pool, ['Red apple.'], ['a','b'])[0, ::-1])
    with pytest.raises(ValueError):
        word_evidence(pool, ['foo'], ['a','c'])


def test_similarity_fallback_and_outlier():
    v = content_vectors(['rivers run', 'rivers run', 'pineapple', 'orange'])
    result = reliable_groups(v, np.array([0,0,0,1]), 3)
    assert result[0] == result[1] >= 0 and (result[2:] == -1).all()
    assert (reliable_groups(v, np.zeros(4), 3) == -1).all()
    assert (reliable_groups(content_vectors(['a', '']), np.ones(2), 3) == -1).all()
    x = np.arange(12).reshape(4,3)
    augmented = within_prompt(x, np.array([1,1,2,2]))
    np.testing.assert_allclose(augmented[:2, 3:].mean(0), 0)


def test_soft_capacity_allows_duplicates_and_ignores_unmatched_rows():
    x = np.array([[10.,0.,0.],[10.,0.,0.],[1.,0.,0.]])
    p = soft_capacity(x, np.array([0,0,-1]))
    assert p.argmax(1).tolist() == [0,0,0]
    np.testing.assert_allclose(p.sum(1),1)
    np.testing.assert_allclose(p[-1],softmax(x[-1] * 2.5))


def test_order_and_missing_group():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(30, 4))
    model = fit_style(x, np.tile(['a','b','c'],10), np.repeat(np.arange(10),3), ['b','a','c'])
    base = rng.normal(size=(5, 3))
    texts = ['rivers run', 'rivers run', 'green apple', 'green apple', 'strawberry']
    groups = np.array([1,1,2,2,3])
    p = style_scores(model, x[:5], base, content_vectors(texts), groups)
    rev = style_scores(model, x[:5][::-1], base[::-1], content_vectors(texts[::-1]), groups[::-1])
    np.testing.assert_allclose(p, rev[::-1], atol=1e-7)
    plain = style_scores(model, x[:5], base, None, None)
    np.testing.assert_allclose(p[-1], softmax(plain[-1] * 2.5))
