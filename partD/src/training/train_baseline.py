"""Run leakage-safe TF-IDF baseline and optionally create a Kaggle submission.

Example (from partD): ``python -m src.training.train_baseline --config configs/baseline.yaml``
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_dataset, make_submission
from src.evaluation.metrics import classification_metrics
from src.evaluation.visualize import save_confusion_matrix
from src.models.tfidf_lr import build_tfidf_lr
from src.data.splits import make_group_splits


def read_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def run(config: dict, base_dir: Path = ROOT) -> dict:
    seed = int(config.get("seed", 42)); np.random.seed(seed)
    data_cfg = config.get("data", {})
    train_path = Path(data_cfg.get("train_path", "train.csv"))
    test_path = Path(data_cfg.get("test_path", "data/local_preview/test_preview.csv"))
    if not train_path.is_absolute():
        train_path = base_dir / train_path
    if not test_path.is_absolute():
        test_path = base_dir / test_path
    train = load_dataset(train_path, train=True)
    text_col = data_cfg.get("text_column", "text"); target_col = data_cfg.get("target_column", "model")
    group_col = data_cfg.get("group_column", "prompt_id")
    X, y, groups = train[text_col], train[target_col], train[group_col]
    val_cfg = config.get("validation", {})
    split_output = base_dir / config.get("outputs", {}).get("results_dir", "experiments/results")
    splits = make_group_splits(y, groups, int(val_cfg.get("n_splits", 5)), int(val_cfg.get("random_state", seed)), split_output)
    oof = np.empty(len(train), dtype=object); fold_rows = []
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        model = build_tfidf_lr(config, seed)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx]); pred = model.predict(X.iloc[va_idx]); oof[va_idx] = pred
        fold_rows.append({"fold": fold, "n_train": len(tr_idx), "n_valid": len(va_idx),
                          "accuracy": accuracy_score(y.iloc[va_idx], pred),
                          "balanced_accuracy": balanced_accuracy_score(y.iloc[va_idx], pred)})
    labels = sorted(y.unique()); metrics = classification_metrics(y, oof, labels)
    metrics.update({"n_samples": len(train), "n_prompts": int(groups.nunique()), "n_classes": len(labels),
                    "fold_balanced_accuracy_mean": float(np.mean([r["balanced_accuracy"] for r in fold_rows])),
                    "fold_balanced_accuracy_std": float(np.std([r["balanced_accuracy"] for r in fold_rows]))})
    out_cfg = config.get("outputs", {}); results = base_dir / out_cfg.get("results_dir", "experiments/results"); preds = base_dir / out_cfg.get("predictions_dir", "experiments/predictions")
    for directory in (results, preds): directory.mkdir(parents=True, exist_ok=True)
    (results / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(results / "baseline_fold_scores.csv", index=False)
    pd.DataFrame({"id": train["id"], "prompt_id": groups, "true_model": y, "predicted_model": oof}).to_csv(preds / "baseline_oof_predictions.csv", index=False)
    save_confusion_matrix(metrics["confusion_matrix"], labels, results / "baseline_confusion_matrix.png", "TF-IDF + Logistic Regression")
    # The committed three-row preview is useful for smoke checks, but it must
    # never be mistaken for the official competition test set or auto-submitted.
    local_preview = (base_dir / "data/local_preview/test_preview.csv").resolve()
    if test_path.exists() and test_path.resolve() != local_preview:
        test = load_dataset(test_path, train=False)
        final_model = build_tfidf_lr(config, seed); final_model.fit(X, y)
        make_submission(test, final_model.predict(test[text_col]), base_dir / "submissions" / "baseline_submission.csv")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args(); config = read_config(args.config)
    metrics = run(config)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "f1_macro", "fold_balanced_accuracy_mean")}, indent=2))


if __name__ == "__main__": main()
