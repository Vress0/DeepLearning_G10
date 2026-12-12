"""Nested prompt-group CV for conservative Phase 4 Logistic Regression tuning."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.data.preprocessing import load_dataset
from src.data.splits import load_group_splits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase4_candidates/c1_nested/validation"
X_PATH = ROOT / "outputs/phase4/final_model/training_embeddings.npy"
SPLIT_PATH = ROOT / "experiments/results/split_indices.npz"
CANDIDATES = (1.0, 2.0, 4.0)
MAX_ITER = 5000


def score(y_true, pred, n_classes):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=np.arange(n_classes), average="macro", zero_division=0)),
    }


def fit_predict(x_train, y_train, x_valid, c):
    model = LogisticRegression(C=c, max_iter=MAX_ITER, class_weight="balanced", solver="lbfgs", random_state=42)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    convergence = any("converge" in str(w.message).lower() for w in caught)
    return model.predict(x_valid), int(model.n_iter_[0]), convergence


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_dataset(ROOT / "train.csv", train=True).reset_index(drop=True)
    labels = sorted(train["model"].astype(str).unique().tolist())
    mapping = {label: i for i, label in enumerate(labels)}
    y = train["model"].astype(str).map(mapping).to_numpy(dtype=np.int64)
    groups = train["prompt_id"].to_numpy()
    x = np.load(X_PATH, mmap_mode="r")
    splits = load_group_splits(SPLIT_PATH, train["model"], train["prompt_id"])
    outer_fold_ids = np.full(len(train), -1, dtype=np.int64)
    for i, (tr, va) in enumerate(splits):
        if set(groups[tr]).intersection(groups[va]):
            raise ValueError(f"Prompt overlap in original outer fold {i + 1}")
        outer_fold_ids[va] = i + 1
    if (outer_fold_ids < 0).any():
        raise ValueError("Original outer split does not cover all training rows")

    started = time.perf_counter()
    nested_oof = np.full(len(y), -1, dtype=np.int64)
    fixed_c1_oof = np.full(len(y), -1, dtype=np.int64)
    fixed_oof = np.full(len(y), -1, dtype=np.int64)
    outer_rows, inner_rows = [], []
    for outer_i, (outer_train, outer_valid) in enumerate(splits, start=1):
        inner_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + outer_i)
        candidate_inner_oof = {}
        candidate_warnings = {}
        for c in CANDIDATES:
            inner_pred = np.full(len(outer_train), -1, dtype=np.int64)
            local_y = y[outer_train]
            local_groups = groups[outer_train]
            inner_splits = list(inner_splitter.split(np.zeros(len(outer_train)), local_y, local_groups))
            for inner_i, (inner_train, inner_valid) in enumerate(inner_splits, start=1):
                train_groups = set(local_groups[inner_train])
                valid_groups = set(local_groups[inner_valid])
                overlap = len(train_groups.intersection(valid_groups))
                if overlap:
                    raise ValueError(f"Prompt overlap in outer {outer_i}/inner {inner_i}")
                pred, n_iter, warned = fit_predict(x[outer_train[inner_train]], local_y[inner_train], x[outer_train[inner_valid]], c)
                inner_pred[inner_valid] = pred
                candidate_warnings[c] = candidate_warnings.get(c, 0) + int(warned)
                inner_rows.append({
                    "outer_fold": outer_i, "inner_fold": inner_i, "C": c,
                    **score(local_y[inner_valid], pred, len(labels)),
                    "n_iter": n_iter, "convergence_warning": warned, "prompt_overlap": overlap,
                })
            if (inner_pred < 0).any():
                raise RuntimeError(f"Incomplete inner OOF predictions for outer fold {outer_i}, C={c}")
            candidate_inner_oof[c] = inner_pred

        inner_scores = {c: score(y[outer_train], pred, len(labels)) for c, pred in candidate_inner_oof.items()}
        selected_c = max(CANDIDATES, key=lambda c: (inner_scores[c]["balanced_accuracy"], inner_scores[c]["macro_f1"], -c))
        nested_pred, nested_iter, nested_warning = fit_predict(x[outer_train], y[outer_train], x[outer_valid], selected_c)
        c1_pred, c1_iter, c1_warning = fit_predict(x[outer_train], y[outer_train], x[outer_valid], 1.0)
        fixed_pred, fixed_iter, fixed_warning = fit_predict(x[outer_train], y[outer_train], x[outer_valid], 4.0)
        nested_oof[outer_valid] = nested_pred
        fixed_c1_oof[outer_valid] = c1_pred
        fixed_oof[outer_valid] = fixed_pred
        nested_scores = score(y[outer_valid], nested_pred, len(labels))
        c1_scores = score(y[outer_valid], c1_pred, len(labels))
        fixed_scores = score(y[outer_valid], fixed_pred, len(labels))
        outer_rows.append({
            "outer_fold": outer_i, "selected_C": selected_c,
            "inner_selected_balanced_accuracy": inner_scores[selected_c]["balanced_accuracy"],
            "inner_selected_macro_f1": inner_scores[selected_c]["macro_f1"],
            "nested_convergence_warning": nested_warning, "nested_n_iter": nested_iter,
            "fixed_C1_convergence_warning": c1_warning, "fixed_C1_n_iter": c1_iter,
            "fixed_C4_convergence_warning": fixed_warning, "fixed_C4_n_iter": fixed_iter,
            "fixed_C1_prediction_changes_vs_fixed_C4": int(np.count_nonzero(c1_pred != fixed_pred)),
            "nested_prediction_changes_vs_fixed_C4": int(np.count_nonzero(nested_pred != fixed_pred)),
            **{f"nested_{k}": v for k, v in nested_scores.items()},
            **{f"fixed_C1_{k}": v for k, v in c1_scores.items()},
            **{f"fixed_C4_{k}": v for k, v in fixed_scores.items()},
            "prompt_overlap": 0,
        })
        print(f"Outer fold {outer_i}/5: selected C={selected_c}; nested BA={nested_scores['balanced_accuracy']:.5f}; fixed C1 BA={c1_scores['balanced_accuracy']:.5f}; fixed C4 BA={fixed_scores['balanced_accuracy']:.5f}", flush=True)

    if (nested_oof < 0).any() or (fixed_c1_oof < 0).any() or (fixed_oof < 0).any():
        raise RuntimeError("Incomplete nested outer OOF predictions")
    outer_df = pd.DataFrame(outer_rows)
    inner_df = pd.DataFrame(inner_rows)
    outer_df.to_csv(OUT / "nested_search_outer_folds.csv", index=False)
    inner_df.to_csv(OUT / "nested_search_inner_folds.csv", index=False)
    pd.DataFrame({
        "row_index": np.arange(len(train)), "id": train["id"].astype(str),
        "fold": outer_fold_ids, "prompt_id": groups,
        "true_model": train["model"].astype(str),
        "nested_selected_prediction": [labels[i] for i in nested_oof],
        "fixed_C1_prediction": [labels[i] for i in fixed_c1_oof],
        "fixed_C4_prediction": [labels[i] for i in fixed_oof],
    }).to_csv(OUT / "nested_search_oof_predictions.csv", index=False)
    nested_total = score(y, nested_oof, len(labels))
    fixed_c1_total = score(y, fixed_c1_oof, len(labels))
    fixed_total = score(y, fixed_oof, len(labels))
    summary = {
        "objective_metric": "balanced_accuracy",
        "outer_splits": "original saved StratifiedGroupKFold folds",
        "inner_splits": "StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + outer_fold_number), separately within each outer training partition",
        "candidates": list(CANDIDATES), "class_weight": "balanced", "solver": "lbfgs", "max_iter": MAX_ITER,
        "nested_selected_outer_oof": nested_total,
        "fixed_C1_outer_oof": fixed_c1_total,
        "fixed_C4_outer_oof": fixed_total,
        "nested_minus_fixed": {key: nested_total[key] - fixed_total[key] for key in nested_total},
        "fixed_C1_minus_fixed_C4": {key: fixed_c1_total[key] - fixed_total[key] for key in fixed_c1_total},
        "outer_selected_C": outer_df.selected_C.tolist(),
        "outer_folds_with_convergence_warning_nested": int(outer_df.nested_convergence_warning.sum()),
        "outer_folds_with_convergence_warning_fixed_C1": int(outer_df.fixed_C1_convergence_warning.sum()),
        "outer_folds_with_convergence_warning_fixed_C4": int(outer_df.fixed_C4_convergence_warning.sum()),
        "fixed_C1_prediction_changes_vs_fixed_C4": int(np.count_nonzero(fixed_c1_oof != fixed_oof)),
        "prediction_changes_vs_fixed_C4": int(np.count_nonzero(nested_oof != fixed_oof)),
        "prompt_leakage": False, "test_labels_used": False, "test_rows_read": False,
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": "Nested group CV estimates the effect of selecting C among these candidates. It is not a Kaggle score; hyperparameter selection still has finite-sample variability.",
    }
    (OUT / "nested_search_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
