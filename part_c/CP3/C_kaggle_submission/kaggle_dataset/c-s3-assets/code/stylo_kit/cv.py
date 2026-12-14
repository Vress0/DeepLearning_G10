"""
stylo_kit.cv — 與 Checkpoint 2 完全相同的切分方式，以及神經網路需要的「訓練折內 early-stopping 切分」。

規則（所有組員共用）：
- 外層：GroupKFold(n_splits=5, shuffle=True, random_state=42)，依 prompt_id。和 CP2 `results/folds.csv` 逐篇相同。
- 任何需要「驗證資料」的訓練決策（early stopping、選 epoch、選學習率、選融合權重）都只能用**外層訓練集內**的切分，
  外層驗證集只能用來最後評分一次。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SEED = 42
N_OUTER = 5


def make_outer_folds(groups, n_splits: int = N_OUTER, seed: int = SEED) -> np.ndarray:
    """每篇文章的外層 fold 編號（0..n_splits-1）。與 CP2 `cp2_experiments.make_outer_folds` 相同。"""
    groups = np.asarray(groups)
    fold = np.full(len(groups), -1)
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(gkf.split(np.zeros(len(groups)), groups=groups)):
        fold[va] = k
    assert (fold >= 0).all()
    return fold


def load_cp2_folds(path: str | Path, ids) -> np.ndarray:
    """讀取 CP2 的 folds.csv，依 id 對齊到目前資料的列順序（找不到的 id 會報錯）。"""
    f = pd.read_csv(path).set_index("id")["fold"]
    ids = pd.Index(ids)
    missing = ids.difference(f.index)
    if len(missing):
        raise KeyError(f"{len(missing)} 個 id 不在 folds.csv 中，例如 {list(missing[:3])}")
    return f.loc[ids].to_numpy()


def assert_group_disjoint(groups, a_idx, b_idx, what: str = "train/val") -> None:
    groups = np.asarray(groups)
    inter = set(groups[a_idx]) & set(groups[b_idx])
    if inter:
        raise AssertionError(f"{what} 有 {len(inter)} 個 prompt 重疊，例如 {sorted(inter)[:3]}")


def early_stopping_split(groups_train, n_splits: int = 5, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """在**外層訓練集內**依 prompt 切出 early-stopping 驗證集（約 1/n_splits 的 prompt）。

    回傳的是相對於外層訓練集的位置索引（0..len(groups_train)-1）。固定取 GroupKFold 的第一個切分，
    所以同一個外層 fold 的所有比較條件都使用相同的 early-stopping 集合。
    """
    groups_train = np.asarray(groups_train)
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_pos, es_pos = next(gkf.split(np.zeros(len(groups_train)), groups=groups_train))
    assert_group_disjoint(groups_train, fit_pos, es_pos, "early-stopping 切分")
    return fit_pos, es_pos


@dataclass
class FoldSplit:
    """一個外層 fold 的所有索引（都是相對於整份訓練資料的列索引）。"""
    fold: int
    train_idx: np.ndarray        # 外層訓練集（fit 前處理器、訓練模型）
    val_idx: np.ndarray          # 外層驗證集（只能最後評分一次）
    fit_idx: np.ndarray          # 外層訓練集中實際用來更新權重的部分
    es_idx: np.ndarray           # 外層訓練集中用來 early stopping／選 epoch 的部分


def iter_fold_splits(groups, fold: np.ndarray, es_splits: int = 5, seed: int = SEED):
    """依序產生每個外層 fold 的 FoldSplit，並檢查所有 prompt 分組規則。"""
    groups = np.asarray(groups)
    for k in sorted(np.unique(fold)):
        tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
        assert_group_disjoint(groups, tr, va, f"fold {k} 外層 train/val")
        fit_pos, es_pos = early_stopping_split(groups[tr], n_splits=es_splits, seed=seed)
        yield FoldSplit(int(k), tr, va, tr[fit_pos], tr[es_pos])
