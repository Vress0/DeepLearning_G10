"""Leakage-safe grouped splits shared by baseline and Transformer experiments."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_group_splits(y, groups, n_splits: int = 5, seed: int = 42,
                      output_dir: str | Path | None = None):
    """Return ``[(train_indices, valid_indices), ...]`` and verify group isolation."""
    y = pd.Series(y).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    assignments = np.full(len(y), -1, dtype=int)
    for fold, (train_idx, valid_idx) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        if set(groups.iloc[train_idx]).intersection(groups.iloc[valid_idx]):
            raise ValueError(f"Group leakage found in fold {fold}")
        assignments[valid_idx] = fold
        splits.append((train_idx, valid_idx))
    if (assignments < 0).any():
        raise ValueError("Some rows were not assigned to a validation fold")
    if output_dir is not None:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_index": np.arange(len(y)), "fold": assignments,
                      "group": groups, "label": y}).to_csv(out / "fold_assignments.csv", index=False)
        np.savez(out / "split_indices.npz",
                 **{f"train_{i}": tr for i, (tr, _) in enumerate(splits)},
                 **{f"valid_{i}": va for i, (_, va) in enumerate(splits)})
    return splits


def load_group_splits(path: str | Path, y, groups):
    """Load previously saved indices and validate row count and group isolation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    archive = np.load(path)
    fold_ids = sorted({int(k.rsplit("_", 1)[1]) for k in archive.files if k.startswith("valid_")})
    if not fold_ids:
        raise ValueError(f"No validation folds found in {path}")
    y = pd.Series(y).reset_index(drop=True); groups = pd.Series(groups).reset_index(drop=True)
    splits = []
    for fold in fold_ids:
        train_idx = np.asarray(archive[f"train_{fold}"], dtype=int)
        valid_idx = np.asarray(archive[f"valid_{fold}"], dtype=int)
        if max(np.max(train_idx), np.max(valid_idx)) >= len(y):
            raise ValueError("Saved split index exceeds current dataset length")
        if set(groups.iloc[train_idx]).intersection(groups.iloc[valid_idx]):
            raise ValueError(f"Group leakage found in saved fold {fold}")
        splits.append((train_idx, valid_idx))
    covered = np.concatenate([va for _, va in splits])
    if len(np.unique(covered)) != len(y) or set(covered) != set(range(len(y))):
        raise ValueError("Saved validation folds do not cover each row exactly once")
    return splits
