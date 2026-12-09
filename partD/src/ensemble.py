"""OOF ensemble utilities: soft voting, weighted voting and stacking."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def _check(probabilities):
    if not probabilities: raise ValueError("at least one model probability matrix is required")
    shape = probabilities[0].shape
    if any(p.shape != shape for p in probabilities): raise ValueError("probability matrices must have equal shapes")


def soft_vote(probabilities):
    _check(probabilities); return np.mean(np.stack(probabilities), axis=0)


def weighted_vote(probabilities, weights):
    _check(probabilities); weights = np.asarray(weights, dtype=float)
    if len(weights) != len(probabilities) or weights.sum() <= 0: raise ValueError("weights must match models and have positive sum")
    weights /= weights.sum(); return np.tensordot(weights, np.stack(probabilities), axes=(0, 0))


def stacking(probabilities, y, seed=42):
    """Fit a meta-classifier. Use ``stacking_group_oof`` for evaluation."""
    _check(probabilities); X = np.concatenate(probabilities, axis=1); y = np.asarray(y)
    final = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(X, y)
    return final.predict(X), final


def stacking_group_oof(probabilities, y, fold_ids, seed=42):
    """Cross-fit meta predictions by the same outer fold IDs as the base OOFs."""
    _check(probabilities); X = np.concatenate(probabilities, axis=1); y = np.asarray(y); fold_ids = np.asarray(fold_ids)
    pred = np.empty_like(y)
    for fold in np.unique(fold_ids):
        tr = np.flatnonzero(fold_ids != fold); va = np.flatnonzero(fold_ids == fold)
        meta = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(X[tr], y[tr]); pred[va] = meta.predict(X[va])
    return pred


def evaluate_oof_ensembles(probability_files, fold_assignments, output_dir, labels=None):
    """Evaluate soft vote and group-cross-fitted stacking on aligned OOF scores."""
    from pathlib import Path
    import json
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    frames = [pd.read_csv(path) for path in probability_files]
    folds = pd.read_csv(fold_assignments)
    for frame in frames:
        if frame.row_index.duplicated().any(): raise ValueError("Duplicate row_index in probability file")
        frame.sort_values("row_index", inplace=True); frame.reset_index(drop=True, inplace=True)
    row_ids = frames[0].row_index.to_numpy()
    if any(not np.array_equal(frame.row_index.to_numpy(), row_ids) for frame in frames[1:]): raise ValueError("OOF probability rows are not aligned")
    folds = folds.set_index("row_index").loc[row_ids].reset_index()
    y_names = frames[0]["true_model"].astype(str).to_numpy() if "true_model" in frames[0] else None
    if y_names is None: raise ValueError("Probability files must include true_model")
    labels = labels or sorted(set(y_names)); mapping = {name: i for i, name in enumerate(labels)}; y = np.asarray([mapping[x] for x in y_names])
    matrices = []
    for frame in frames:
        if "true_model" not in frame or not np.array_equal(frame.true_model.astype(str).to_numpy(), y_names): raise ValueError("OOF labels do not align")
        if "true_model" not in frame: frame["true_model"] = y_names
        cols = [f"prob_{label}" for label in labels]
        if not set(cols).issubset(frame.columns): raise ValueError("OOF probability columns missing or class order mismatch")
        matrices.append(frame[cols].to_numpy(dtype=float))
    soft = soft_vote(matrices).argmax(1); stacked = stacking_group_oof(matrices, y, folds.fold.to_numpy())
    weight_grid = [
        np.ones(len(matrices), dtype=float),
        np.asarray([2.0 if i == 1 else 1.0 for i in range(len(matrices))]),
        np.asarray([2.0 if i == 0 else 1.0 for i in range(len(matrices))]),
    ]
    weighted = np.empty_like(y)
    for fold in np.unique(folds.fold.to_numpy()):
        tr = np.flatnonzero(folds.fold.to_numpy() != fold); va = np.flatnonzero(folds.fold.to_numpy() == fold)
        best_w = weight_grid[0]; best_score = -np.inf
        for candidate in weight_grid:
            score = balanced_accuracy_score(y[tr], weighted_vote([m[tr] for m in matrices], candidate).argmax(1))
            if score > best_score: best_score, best_w = score, candidate
        weighted[va] = weighted_vote([m[va] for m in matrices], best_w).argmax(1)
    rows = []
    for method, pred in (("soft_vote_equal", soft), ("weighted_vote_group_cv", weighted), ("stacking_group_oof", stacked)):
        rows.append({"method": method, "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred), "f1_macro": f1_score(y, pred, labels=np.arange(len(labels)), average="macro", zero_division=0)})
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "ensemble_comparison.csv", index=False)
    return pd.DataFrame(rows)


def labels_to_probabilities(predictions: pd.Series, labels: list[str]) -> np.ndarray:
    lookup = {label: i for i, label in enumerate(labels)}; out = np.zeros((len(predictions), len(labels)), dtype=float)
    for row, value in enumerate(predictions): out[row, lookup[value]] = 1.0
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--predictions", nargs="+", required=True); p.add_argument("--output", default="experiments/results/ensemble_metrics.csv"); args = p.parse_args()
    frames = [pd.read_csv(x) for x in args.predictions]
    if any(len(x) != len(frames[0]) for x in frames): raise SystemExit("Prediction files have different row counts")
    labels = sorted(set(frames[0]["true_model"]))
    probs = [labels_to_probabilities(f["predicted_model"], labels) for f in frames]; y = frames[0]["true_model"].map({x: i for i, x in enumerate(labels)}).to_numpy()
    rows = []
    for name, prediction in (("soft_vote", soft_vote(probs).argmax(1)), ("weighted_vote", weighted_vote(probs, [1] * len(probs)).argmax(1))): rows.append({"method": name, "balanced_accuracy": balanced_accuracy_score(y, prediction)})
    stacked, _ = stacking(probs, y); rows.append({"method": "stacking", "balanced_accuracy": balanced_accuracy_score(y, stacked)})
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out, index=False); print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__": main()
