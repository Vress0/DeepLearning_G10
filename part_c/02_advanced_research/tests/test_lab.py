"""Small offline tests. No competition files or external dataset needed."""
import itertools
import numpy as np
import pandas as pd
import pytest

from external import features, predict_external
from joint import infer_groups, soft_group, votes
from evaluate import hard, paired


def test_simple_batches():
    assert len(infer_groups([])) == 0
    assert len(infer_groups(['hello'])) == 1
    assert len(set(infer_groups(['!', 'the']))) == 2
    groups = infer_groups(['apples pears', 'whale dolphin', 'apples pears'])
    assert groups[0] == groups[2] != groups[1]


def test_soft_local_permutation_and_fallback():
    x = np.random.default_rng(0).normal(size=(8, 3))
    g = np.array([1, 1, 1, 2, 3, 3, 3, 3])
    out = soft_group(x, g)
    np.testing.assert_equal(x[3:], out[3:])
    np.testing.assert_allclose(soft_group(x[::-1], g[::-1]), out[::-1])
    np.testing.assert_allclose(soft_group(x[:3], g[:3]), out[:3])
    duplicate = np.array([[10., 0.], [10., 0.]])
    assert list(soft_group(duplicate, np.ones(2)).argmax(1)) == [0, 0]


def test_assignment():
    x = np.array([[4., 2., 0.], [5., 0., -1.]])
    y = hard(x, np.ones(2))
    assert y[0] != y[1]
    best = max(x[0,i]+x[1,j] for i,j in itertools.permutations(range(3), 2))
    assert x[0,y[0]]+x[1,y[1]] == best


def test_external_order_and_independence():
    texts = ['Apple and pear.', 'Pear or pineapple?']
    state = {}
    x = features(texts, state, fit=True)
    state.update(weights=np.ones((2, x.shape[1]), dtype=np.float32),
                 bias=np.array([1., 2.]), labels=np.array(['b','a']))
    pred = predict_external(texts, state, ['a','b'])
    np.testing.assert_allclose(pred[0], predict_external(texts[:1], state, ['a','b'])[0])
    np.testing.assert_allclose(pred[:,0]-pred[:,1], 1.)
    with pytest.raises(ValueError):
        predict_external(texts, state, ['a','c'])


def test_blend():
    p = np.array([[.5, .5], [.7, .3]])
    out = votes(p, np.ones_like(p))
    assert np.isfinite(out['blend']).all()
    assert out['blend'][1].argmax() == 0
    with pytest.raises(ValueError):
        votes(p * 2, p)


def test_bootstrap():
    df = pd.DataFrame({'prompt_id':[1,1,2,2], 'model':['A','B','A','B']})
    pred = pd.DataFrame(dict.fromkeys(['S3','S3_soft','blend_soft','blend_hard'], df.model))
    pred['blend'] = 'A'
    first = paired(df, pred).iloc[0]
    assert first.oof_delta == first.lower == first.upper == -0.5


def test_class_correction_order_and_batch_independence():
    from calibrate import corrected_log_scores
    labels = np.array(['z', 'a', 'b'])
    x = np.eye(3)
    scores = corrected_log_scores(x, labels, x, labels)
    np.testing.assert_array_equal(scores.argmax(1), np.arange(3))
    single = corrected_log_scores(x, labels, x[:1], labels[::-1])
    np.testing.assert_allclose(scores[:1, ::-1], single)
    assert np.isfinite(corrected_log_scores(x, labels, 1e6 * x, labels)).all()
    with pytest.raises(ValueError):
        corrected_log_scores(x[:2], labels[:2], x, labels)
    with pytest.raises(ValueError):
        corrected_log_scores(x[:, :2], labels, x, labels)
