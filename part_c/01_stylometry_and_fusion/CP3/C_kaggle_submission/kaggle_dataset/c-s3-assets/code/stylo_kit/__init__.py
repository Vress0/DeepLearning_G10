"""
stylo_kit — Name That LLM 文體特徵整合套件（C 組提供給 D 組）

最常用的三個入口：
    from stylo_kit import extract_raw, StyloFeaturizer          # 原始文章 → 文體特徵（無狀態／fold-safe 標準化）
    from stylo_kit.cv import make_outer_folds, iter_fold_splits  # 與 CP2 相同的 GroupKFold
    from stylo_kit.torch_fusion import FusionHead                # PyTorch 融合分類頭（需要 torch）

只有 `torch_fusion` 與 `experiment` 需要 PyTorch；特徵萃取只需要 numpy／pandas／scikit-learn／nltk。
"""
from .features import ALL_FEATURES, CP2_NEW_FEATURES, FEATURE_GROUPS, FEATURE_VERSION, extract_features, set_nltk_dir
from .featurizer import CP1_FEATURES, StyloFeaturizer, extract_raw
from .metrics import MODEL_ORDER, PROVIDER, decode_labels, encode_labels

__version__ = "1.0.0"
__all__ = ["ALL_FEATURES", "CP1_FEATURES", "CP2_NEW_FEATURES", "FEATURE_GROUPS", "FEATURE_VERSION", "MODEL_ORDER",
           "PROVIDER", "StyloFeaturizer", "decode_labels", "encode_labels", "extract_features", "extract_raw",
           "set_nltk_dir"]
