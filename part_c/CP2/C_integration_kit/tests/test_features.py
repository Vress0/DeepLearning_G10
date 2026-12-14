import inspect

import numpy as np
import pandas as pd

from conftest import CP2_FEATS, needs_cp2, needs_train
import stylo_kit
from stylo_kit import features as SF


def test_self_test_and_count():
    SF._self_test()
    assert len(SF.ALL_FEATURES) == 122 and len(SF.CP2_NEW_FEATURES) == 28
    assert stylo_kit.FEATURE_VERSION == "2.0.0"


def test_only_text_is_used():
    assert list(inspect.signature(SF.extract_features).parameters) == ["text"]


def test_bundled_punkt_is_used():
    import nltk
    SF._ensure_punkt()
    path = str(nltk.data.find("tokenizers/punkt_tab/english/"))
    assert "stylo_kit" in path, path


def test_unicode_is_not_normalized():
    a = SF.extract_features("It's fine—really.")
    b = SF.extract_features("It’s fine—really.")
    assert a["has_sq_straight"] == 1 and a["has_sq_curly"] == 0
    assert b["has_sq_straight"] == 0 and b["has_sq_curly"] == 1


@needs_train
@needs_cp2
def test_identical_to_cp2_document_features(train_df):
    cp2 = pd.read_csv(CP2_FEATS)
    assert (cp2.id.to_numpy() == train_df.id.to_numpy()).all()
    ours = stylo_kit.extract_raw(train_df.text)
    diff = (ours[SF.ALL_FEATURES].astype(float) - cp2[SF.ALL_FEATURES].astype(float)).abs().to_numpy().max()
    assert diff < 1e-9, diff
