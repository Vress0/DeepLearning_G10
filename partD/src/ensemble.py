"""OOF ensemble utilities: soft voting, weighted voting and stacking."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold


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
    """OOF stacker trained on base probabilities; returns fitted meta predictions."""
    _check(probabilities); X = np.concatenate(probabilities, axis=1); y = np.asarray(y)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed); pred = np.empty_like(y)
    for tr, va in cv.split(X, y):
        meta = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(X[tr], y[tr]); pred[va] = meta.predict(X[va])
    final = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(X, y)
    return pred, final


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
