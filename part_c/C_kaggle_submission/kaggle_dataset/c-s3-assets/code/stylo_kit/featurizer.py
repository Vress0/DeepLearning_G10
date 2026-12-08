"""
stylo_kit.featurizer — 原始文章 → 標準化文體特徵向量（fold-safe）

兩層設計：
1. `extract_raw(texts)`：無狀態，原始文章 → 122 個原始文體特徵（DataFrame）。可以事先對全部文章計算。
2. `StyloFeaturizer`：有狀態（scikit-learn 介面）。`fit` 只能用**訓練折**：
   one-hot（類別固定）→ 移除訓練折常數欄 → 以訓練折平均／標準差標準化 → 截斷 ±clip。
   和 CP2 的 `StyloBlock(mode="all", fused=False)` 數值相同（tests/test_featurizer.py 驗證）。

>>> fz = StyloFeaturizer().fit(train_texts)          # 只用訓練折
>>> s_train = fz.transform(train_texts)              # np.float32, shape (n, fz.n_features_out_)
>>> s_val = fz.transform(val_texts)
>>> fz.save_json("stylo_featurizer_fold0.json")       # 推論時 StyloFeaturizer.load_json(...)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import features as SF

NOMINAL_LEVELS = ["none", "a_only", "b_only", "mixed"]
CP1_FEATURES = [c for c in SF.ALL_FEATURES if c not in SF.CP2_NEW_FEATURES]
FEATURE_SETS = {"all": SF.ALL_FEATURES, "cp1": CP1_FEATURES}


def extract_raw(texts: Iterable[str], on_error: str = "nan") -> pd.DataFrame:
    """原始文章 → 原始文體特徵（122 欄，順序固定為 features.ALL_FEATURES）。

    on_error="nan"：無法計算的文章（例如沒有任何英數字詞）整列為 NaN，並發出警告；
    on_error="raise"：直接拋出例外。
    """
    rows, bad = [], []
    for i, t in enumerate(texts):
        if not isinstance(t, str):
            raise TypeError(f"第 {i} 筆不是字串：{type(t)}")
        try:
            rows.append(SF.extract_features(t))
        except ValueError:
            if on_error == "raise":
                raise
            rows.append({c: np.nan for c in SF.ALL_FEATURES})
            bad.append(i)
    if bad:
        warnings.warn(f"{len(bad)} 篇文章無法計算文體特徵（沒有英數字詞），已設為 NaN：索引 {bad[:10]}…", stacklevel=2)
    return pd.DataFrame(rows, columns=SF.ALL_FEATURES)


def expand_nominal(raw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """名目字形特徵（0–3）展開成固定 4 欄 one-hot；類別固定，不需要 fit。NaN 列在 one-hot 中全為 NaN。"""
    out = []
    for c in cols:
        if c in SF.NOMINAL_FEATURES:
            v = raw[c]
            for k, lab in enumerate(NOMINAL_LEVELS):
                out.append((v == k).astype(float).where(v.notna()).rename(f"{c}={lab}"))
        else:
            out.append(raw[c].astype(float))
    return pd.concat(out, axis=1)


class StyloFeaturizer(BaseEstimator, TransformerMixin):
    """文體特徵向量化器。輸入可以是原始文章（str 的序列），或 `extract_raw` 的輸出 DataFrame（避免重複計算）。

    Parameters
    ----------
    feature_set : "all"（122 個）或 "cp1"（CP1 的 94 個）
    clip : 標準化後截斷的絕對值上限（CP2 使用 5.0）
    """

    def __init__(self, feature_set: str = "all", clip: float = 5.0):
        self.feature_set = feature_set
        self.clip = clip

    # ---- 內部 ----
    def _raw(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in FEATURE_SETS[self.feature_set] if c not in X.columns]
            if missing:
                raise ValueError(f"DataFrame 缺少文體特徵欄位：{missing[:5]}…（請傳入 extract_raw 的輸出或原始文章）")
            return X
        if isinstance(X, str):
            raise TypeError("請傳入文章的序列（list／Series），不是單一字串；單篇請用 [text]")
        return extract_raw(X)

    # ---- scikit-learn 介面 ----
    def fit(self, X, y=None):
        """只用訓練資料計算：保留哪些欄、平均、標準差。y 不會被使用（保留參數以相容 Pipeline）。"""
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set 必須是 {list(FEATURE_SETS)}")
        cols = FEATURE_SETS[self.feature_set]
        E = expand_nominal(self._raw(X), cols)
        ok = E.notna().all(axis=1).to_numpy()
        if ok.sum() < 2:
            raise ValueError("可用的訓練文章少於 2 篇，無法估計標準差")
        Xf = E.to_numpy()[ok]
        std = Xf.std(0)
        keep = std > 0                                            # 訓練折常數欄（例如 Markdown 特徵）移除
        self.input_features_ = list(cols)
        self.feature_names_out_ = E.columns[keep].tolist()
        self.mean_ = Xf[:, keep].mean(0)
        self.scale_ = std[keep]
        self.n_features_out_ = int(keep.sum())
        self.n_fit_samples_ = int(ok.sum())
        self.feature_version_ = SF.FEATURE_VERSION
        return self

    def transform(self, X) -> np.ndarray:
        self._check_fitted()
        E = expand_nominal(self._raw(X), self.input_features_)[self.feature_names_out_].to_numpy()
        Z = (E - self.mean_) / self.scale_
        Z = np.clip(Z, -self.clip, self.clip)
        nan_rows = np.isnan(Z).any(axis=1)
        if nan_rows.any():
            warnings.warn(f"{int(nan_rows.sum())} 篇文章的文體特徵無法計算，已補 0（＝訓練折平均）", stacklevel=2)
            Z[np.isnan(Z)] = 0.0
        return Z.astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        self._check_fitted()
        return np.array(self.feature_names_out_, dtype=object)

    def _check_fitted(self):
        if not hasattr(self, "mean_"):
            raise RuntimeError("StyloFeaturizer 尚未 fit；請先用訓練折呼叫 fit()")

    # ---- 存取（JSON，不使用 pickle）----
    def to_dict(self) -> dict:
        self._check_fitted()
        return {"class": "StyloFeaturizer", "feature_version": self.feature_version_, "feature_set": self.feature_set,
                "clip": self.clip, "input_features": self.input_features_, "feature_names_out": self.feature_names_out_,
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist(), "n_fit_samples": self.n_fit_samples_}

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load_json(cls, path: str | Path) -> "StyloFeaturizer":
        d = json.loads(Path(path).read_text())
        if d.get("feature_version") != SF.FEATURE_VERSION:
            raise ValueError(f"特徵版本不符：檔案 {d.get('feature_version')} vs 程式 {SF.FEATURE_VERSION}")
        obj = cls(feature_set=d["feature_set"], clip=d["clip"])
        obj.input_features_ = d["input_features"]
        obj.feature_names_out_ = d["feature_names_out"]
        obj.mean_ = np.asarray(d["mean"], dtype=float)
        obj.scale_ = np.asarray(d["scale"], dtype=float)
        obj.n_features_out_ = len(obj.feature_names_out_)
        obj.n_fit_samples_ = d["n_fit_samples"]
        obj.feature_version_ = d["feature_version"]
        return obj
