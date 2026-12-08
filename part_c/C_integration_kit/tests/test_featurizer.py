import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import CP2_DIR, CP2_FEATS, CP2_FOLDS, needs_cp2, synthetic_corpus
from stylo_kit import ALL_FEATURES, CP1_FEATURES, StyloFeaturizer, extract_raw


@pytest.fixture(scope="module")
def corpus():
    df = synthetic_corpus()
    return df, extract_raw(df.text)


def test_fit_transform_shapes(corpus):
    df, raw = corpus
    fz = StyloFeaturizer().fit(raw.iloc[:200])
    Z = fz.transform(raw.iloc[200:])
    assert Z.dtype == np.float32 and Z.shape == (len(raw) - 200, fz.n_features_out_)
    assert np.abs(Z).max() <= 5.0 + 1e-6
    assert len(fz.get_feature_names_out()) == fz.n_features_out_


def test_texts_and_raw_dataframe_give_same_result(corpus):
    df, raw = corpus
    a = StyloFeaturizer().fit(df.text[:100]).transform(df.text[100:150])
    b = StyloFeaturizer().fit(raw.iloc[:100]).transform(raw.iloc[100:150])
    assert np.array_equal(a, b)


def test_fit_uses_only_given_rows(corpus):
    """fit 的統計量只取決於訓練列；之後 transform 任何資料都不會改變它。"""
    df, raw = corpus
    fz = StyloFeaturizer().fit(raw.iloc[:200])
    mean0, scale0 = fz.mean_.copy(), fz.scale_.copy()
    weird = raw.iloc[200:].copy() * 7 + 3
    fz.transform(weird)
    assert np.array_equal(mean0, fz.mean_) and np.array_equal(scale0, fz.scale_)
    raw2 = raw.copy(); raw2.iloc[200:] = raw2.iloc[200:] * 0 - 9               # 破壞非訓練列
    fz2 = StyloFeaturizer().fit(raw2.iloc[:200])
    assert np.array_equal(fz.transform(raw.iloc[:200]), fz2.transform(raw2.iloc[:200]))


def test_json_roundtrip(corpus, tmp_path):
    df, raw = corpus
    fz = StyloFeaturizer().fit(raw.iloc[:200])
    fz.save_json(tmp_path / "fz.json")
    fz2 = StyloFeaturizer.load_json(tmp_path / "fz.json")
    assert np.array_equal(fz.transform(raw), fz2.transform(raw))


def test_bad_text_becomes_zero_vector(corpus):
    df, raw = corpus
    fz = StyloFeaturizer().fit(df.text[:100])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Z = fz.transform(["— ... !!!", df.text.iloc[150]])
    assert np.all(Z[0] == 0) and not np.all(Z[1] == 0)
    assert any("無法計算" in str(x.message) for x in w)


def test_single_string_rejected():
    with pytest.raises(TypeError):
        StyloFeaturizer().fit("just one string")


def test_cp1_feature_set(corpus):
    df, raw = corpus
    fz = StyloFeaturizer(feature_set="cp1").fit(raw.iloc[:200])
    assert set(fz.input_features_) == set(CP1_FEATURES) and len(CP1_FEATURES) == 94


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        StyloFeaturizer().transform(["A sentence."])


@needs_cp2
def test_matches_cp2_stylo_block_on_fold0():
    """與 CP2 實驗中實際使用的 StyloBlock（mode='all'，未融合）數值相同。"""
    sys.path.insert(0, str(CP2_DIR))
    import cp2_experiments as XP
    feats = pd.read_csv(CP2_FEATS)
    fold = pd.read_csv(CP2_FOLDS).fold.to_numpy()
    tr, va = np.where(fold != 0)[0], np.where(fold == 0)[0]
    F = feats[ALL_FEATURES]
    blk = XP.StyloBlock("all", ALL_FEATURES, 1.0, fused=False)
    a_tr = blk.fit_transform(F.iloc[tr], feats.model.to_numpy()[tr], feats.prompt_id.to_numpy()[tr])
    a_va = blk.transform(F.iloc[va])
    fz = StyloFeaturizer().fit(F.iloc[tr])
    assert fz.feature_names_out_ == blk.keep_cols
    assert np.allclose(fz.transform(F.iloc[tr]), a_tr, atol=1e-5)
    assert np.allclose(fz.transform(F.iloc[va]), a_va, atol=1e-5)
