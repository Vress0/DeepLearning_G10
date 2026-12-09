"""Collect comparable metrics from experiment JSON files."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from src.evaluation.visualize import save_confusion_matrix, save_model_comparison


def collect_metrics(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("**/*metrics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8")); rows.append({"model": path.stem.replace("_metrics", ""), **{k: data.get(k) for k in ("accuracy", "balanced_accuracy", "f1_macro", "fold_balanced_accuracy_mean")}})
        except (OSError, json.JSONDecodeError):
            continue
    return pd.DataFrame(rows)


def compare_oof(prediction_files: dict[str, str | Path], fold_assignments: str | Path,
                output_dir: str | Path, labels: list[str] | None = None,
                source_train_csv: str | Path | None = None) -> pd.DataFrame:
    """Align OOF files by row_index, score against the same saved fold assignment,
    and write model/fold tables plus confusion matrices and a comparison chart.
    """
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(fold_assignments)
    id_to_row = None
    if source_train_csv is not None:
        source = pd.read_csv(source_train_csv, usecols=["id"])
        id_to_row = {value: i for i, value in enumerate(source["id"])}
    if not {"row_index", "fold"}.issubset(folds.columns):
        raise ValueError("fold assignments must include row_index and fold")
    labels = labels or sorted(pd.read_csv(next(iter(prediction_files.values())))["true_model"].unique())
    fold_rows = []; summary_rows = []; cm_dir = out / "confusion_matrices"; cm_dir.mkdir(exist_ok=True)
    for model_name, path in prediction_files.items():
        frame = pd.read_csv(path)
        if "row_index" not in frame.columns:
            if "id" not in frame.columns or id_to_row is None:
                raise ValueError(f"{path} has no row_index; provide source_train_csv and an id column")
            frame["row_index"] = frame["id"].map(id_to_row)
            if frame["row_index"].isna().any(): raise ValueError(f"Unknown id in OOF file {path}")
            frame["row_index"] = frame["row_index"].astype(int)
        required = {"row_index", "true_model", "predicted_model"}
        if not required.issubset(frame.columns): raise ValueError(f"{path} needs columns {sorted(required)}")
        if frame["row_index"].duplicated().any(): raise ValueError(f"Duplicate OOF row_index in {path}")
        aligned = folds[["row_index", "fold"]].merge(frame, on="row_index", how="left", validate="one_to_one")
        if aligned["predicted_model"].isna().any() or aligned["true_model"].isna().any():
            raise ValueError(f"OOF predictions incomplete for {model_name}")
        if len(aligned) != len(folds): raise ValueError(f"OOF row count mismatch for {model_name}")
        if not np.array_equal(aligned["true_model"].astype(str).to_numpy(), frame.set_index("row_index").loc[aligned.row_index, "true_model"].astype(str).to_numpy()):
            raise ValueError(f"OOF labels misaligned for {model_name}")
        y_true = aligned["true_model"].astype(str); y_pred = aligned["predicted_model"].astype(str)
        values = {"model": model_name, "accuracy": accuracy_score(y_true, y_pred),
                  "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                  "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}
        summary_rows.append(values)
        for fold, part in aligned.groupby("fold", sort=True):
            fold_rows.append({"model": model_name, "fold": int(fold), "accuracy": accuracy_score(part.true_model, part.predicted_model),
                              "balanced_accuracy": balanced_accuracy_score(part.true_model, part.predicted_model),
                              "f1_macro": f1_score(part.true_model, part.predicted_model, labels=labels, average="macro", zero_division=0)})
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"{model_name}_confusion_matrix.csv", index_label="true_model")
        normalized_cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pd.DataFrame(normalized_cm, index=labels, columns=labels).to_csv(out / f"{model_name}_normalized_confusion_matrix.csv", index_label="true_model")
        pd.DataFrame(classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)).T.to_csv(out / f"{model_name}_classification_report.csv", index_label="class")
        save_confusion_matrix(cm, labels, cm_dir / f"{model_name}.png", model_name)
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(12, 10)); sns.heatmap(normalized_cm, cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set(title=f"{model_name} normalized confusion matrix", xlabel="Predicted", ylabel="Actual"); ax.tick_params(axis="x", rotation=90); fig.tight_layout(); fig.savefig(cm_dir / f"{model_name}_normalized.png", dpi=200); plt.close(fig)
    summary = pd.DataFrame(summary_rows); by_fold = pd.DataFrame(fold_rows)
    summary.to_csv(out / "model_comparison.csv", index=False); by_fold.to_csv(out / "fold_comparison.csv", index=False)
    save_model_comparison(summary, out / "balanced_accuracy_comparison.png")
    for metric in ("accuracy", "balanced_accuracy", "f1_macro"):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4)); summary.plot.bar(x="model", y=metric, ax=ax, legend=False, color="#3478a8")
        ax.set_ylabel(metric); ax.set_title(f"OOF {metric.replace('_', ' ').title()}"); ax.tick_params(axis="x", rotation=25); fig.tight_layout(); fig.savefig(out / f"{metric}_comparison.png", dpi=200); plt.close(fig)
    return summary
