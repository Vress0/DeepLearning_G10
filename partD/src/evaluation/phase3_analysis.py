"""Create Phase 3 same-fold comparison, ensemble results, and report."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

from src.evaluation.compare import compare_oof
from src.ensemble import evaluate_oof_ensembles

ROOT = Path(__file__).resolve().parents[2]
PHASE3 = ROOT / "outputs/phase3"


def _save_ensemble_artifacts(pred_sets, y_names, labels, folds, row_indices, output_dir: Path) -> list[dict]:
    from sklearn.metrics import classification_report

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, pred in pred_sets.items():
        names = np.asarray(labels)[pred]
        rows.append({"model": method, "accuracy": accuracy_score(y_names, names),
                     "balanced_accuracy": balanced_accuracy_score(y_names, names),
                     "f1_macro": f1_score(y_names, names, labels=labels, average="macro", zero_division=0)})
        cm = confusion_matrix(y_names, names, labels=labels)
        pd.DataFrame({"row_index": row_indices, "true_model": y_names,
                      "predicted_model": names}).to_csv(output_dir / f"{method}_oof_predictions.csv", index=False)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            output_dir / f"{method}_confusion_matrix.csv", index_label="true_model")
        report = pd.DataFrame(classification_report(
            y_names, names, labels=labels, output_dict=True, zero_division=0)).T
        report.to_csv(output_dir / f"{method}_classification_report.csv", index_label="class")
        normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        for matrix, title, suffix, fmt in (
            (cm, f"{method}: confusion matrix", "", "d"),
            (normalized, f"{method}: normalized confusion matrix", "_normalized", ".2f"),
        ):
            fig, ax = plt.subplots(figsize=(13, 10))
            sns.heatmap(matrix, cmap="Blues", xticklabels=labels, yticklabels=labels,
                        annot=False, fmt=fmt, ax=ax)
            ax.set(title=title, xlabel="Predicted model", ylabel="True model")
            ax.tick_params(axis="x", rotation=60); fig.tight_layout()
            fig.savefig(output_dir / f"{method}_confusion_matrix{suffix}.png", dpi=220)
            plt.close(fig)
        for fold in np.unique(folds):
            ix = folds == fold
            rows[-1].setdefault("fold_scores", []).append({
                "fold": int(fold), "accuracy": accuracy_score(y_names[ix], names[ix]),
                "balanced_accuracy": balanced_accuracy_score(y_names[ix], names[ix]),
                "f1_macro": f1_score(y_names[ix], names[ix], labels=labels,
                                     average="macro", zero_division=0),
            })
    return rows


def _save_mean_curves(model_dirs: list[tuple[str, Path]], output_dir: Path) -> None:
    curve_dir = output_dir / "mean_training_curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("train_loss", "validation_loss", "f1_macro", "balanced_accuracy")
    for name, root in model_dirs:
        fold_frames = []
        for fold in range(1, 6):
            path = root / f"fold_{fold}" / "epoch_metrics.csv"
            if path.exists():
                frame = pd.read_csv(path); frame["fold"] = fold; fold_frames.append(frame)
        if not fold_frames:
            continue
        combined = pd.concat(fold_frames, ignore_index=True)
        grouped = combined.groupby("epoch")[list(metrics)].agg(["mean", "std"])
        grouped.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else col
                           for col in grouped.columns]
        grouped = grouped.reset_index()
        grouped.to_csv(curve_dir / f"{name}_mean_curves.csv", index=False)
        for metric in metrics:
            fig, ax = plt.subplots(figsize=(7, 4))
            x = grouped["epoch"]
            mean = grouped[f"{metric}_mean"]
            std = grouped[f"{metric}_std"].fillna(0)
            ax.plot(x, mean, marker="o", label=f"{metric} mean")
            ax.fill_between(x, mean - std, mean + std, alpha=.2, label="±1 SD")
            ax.set(title=f"{name}: five fold mean {metric.replace('_', ' ')}",
                   xlabel="Epoch", ylabel=metric.replace("_", " ").title())
            ax.legend(); fig.tight_layout()
            fig.savefig(curve_dir / f"{name}_{metric}_mean.png", dpi=220); plt.close(fig)


def _parameter_counts(model_root: Path, fold: int = 1) -> tuple[int | None, int | None]:
    """Count stored model tensors; LoRA adapter files store trainable tensors only."""
    try:
        from safetensors import safe_open
        model_dir = model_root / f"fold_{fold}" / "best_model"
        file = next(model_dir.glob("*.safetensors"))
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            count = sum(int(np.prod(handle.get_slice(key).get_shape())) for key in handle.keys())
        return count, count if "lora" in model_root.name else None
    except (ImportError, OSError, StopIteration):
        return None, None


def _save_class_metric_charts(prediction_files: dict[str, Path], labels: list[str], output_dir: Path) -> None:
    from sklearn.metrics import classification_report

    class_dir = output_dir / "per_class_metrics"
    class_dir.mkdir(parents=True, exist_ok=True)
    for model_name, path in prediction_files.items():
        frame = pd.read_csv(path)
        report = classification_report(frame.true_model.astype(str), frame.predicted_model.astype(str),
                                       labels=labels, output_dict=True, zero_division=0)
        metrics = pd.DataFrame({label: {key: report[label][key]
                                        for key in ("precision", "recall", "f1-score")}
                                for label in labels}).T
        metrics.index.name = "model_class"
        metrics.to_csv(class_dir / f"{model_name}_metrics.csv")
        fig, ax = plt.subplots(figsize=(14, 6))
        metrics.plot(kind="bar", ax=ax, width=.82)
        ax.set(title=f"{model_name}: per-class performance", xlabel="True model class",
               ylabel="Score", ylim=(0, 1))
        ax.legend(title="Metric"); ax.tick_params(axis="x", rotation=60)
        fig.tight_layout(); fig.savefig(class_dir / f"{model_name}.png", dpi=220); plt.close(fig)


def run() -> dict:
    folds_path = ROOT / "experiments/results/fold_assignments.csv"
    train_path = ROOT / "train.csv"
    train = pd.read_csv(train_path)
    prediction_files = {
        "TF-IDF + Logistic Regression": ROOT / "experiments/predictions/baseline_oof_predictions.csv",
        "Frozen DeBERTa + Logistic Regression": PHASE3 / "frozen_embedding/predictions/frozen_embedding_oof_predictions.csv",
        "DeBERTa Full Fine-tuning": PHASE3 / "full_finetuning/oof_predictions.csv",
        "DeBERTa LoRA (final)": PHASE3 / "lora_final/oof_predictions.csv",
    }
    final_dir = PHASE3 / "comparison/final"
    summary = compare_oof(prediction_files, folds_path, final_dir, source_train_csv=train_path)
    labels = sorted(train["model"].astype(str).unique())
    _save_class_metric_charts(prediction_files, labels, final_dir)

    # Add a clearly-labelled initial LoRA diagnostic (LR too low for the new head).
    diagnostic = pd.read_csv(PHASE3 / "lora/oof_predictions.csv")
    diagnostic["row_index"] = diagnostic["row_index"].astype(int)
    diagnostic_path = PHASE3 / "lora/diagnostic_oof_predictions.csv"
    diagnostic.to_csv(diagnostic_path, index=False)
    diagnostic_summary = compare_oof({"LoRA initial LR diagnostic": diagnostic_path}, folds_path,
                                     PHASE3 / "comparison/diagnostic", source_train_csv=train_path)
    summary = pd.concat([summary, diagnostic_summary], ignore_index=True)

    probability_paths = [
        PHASE3 / "frozen_embedding/predictions/frozen_embedding_oof_probabilities.csv",
        PHASE3 / "full_finetuning/oof_probabilities.csv",
        PHASE3 / "lora_final/oof_probabilities.csv",
    ]
    for path in probability_paths:
        frame = pd.read_csv(path)
        if "true_model" not in frame:
            frame["true_model"] = train.iloc[frame["row_index"].astype(int)]["model"].to_numpy()
            frame.to_csv(path, index=False)
    evaluate_oof_ensembles(probability_paths, folds_path, final_dir)

    # Ensemble predictions and confusion matrices are saved from the aligned OOF probability files.
    prob_frames = [pd.read_csv(p).sort_values("row_index").reset_index(drop=True) for p in probability_paths]
    y_names = prob_frames[0]["true_model"].astype(str).to_numpy()
    probability_labels = sorted(set(y_names)); cols = [f"prob_{label}" for label in probability_labels]
    probs = [f[cols].to_numpy(float) for f in prob_frames]
    folds = pd.read_csv(folds_path).sort_values("row_index")["fold"].to_numpy()
    from src.ensemble import soft_vote, weighted_vote, stacking_group_oof
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    y = np.asarray([{label: i for i, label in enumerate(probability_labels)}[v] for v in y_names])
    pred_sets = {
        "soft_vote_equal": soft_vote(probs).argmax(1),
        "weighted_vote_group_cv": np.empty_like(y),
        "stacking_group_oof": stacking_group_oof(probs, y, folds),
    }
    grid = [np.ones(len(probs)), np.array([2.0, 1.0, 1.0]), np.array([1.0, 2.0, 1.0])]
    for fold in np.unique(folds):
        tr = np.flatnonzero(folds != fold); va = np.flatnonzero(folds == fold); best_w = grid[0]; best_score = -1
        for w in grid:
            score = balanced_accuracy_score(y[tr], weighted_vote([p[tr] for p in probs], w).argmax(1))
            if score > best_score: best_w, best_score = w, score
        pred_sets["weighted_vote_group_cv"][va] = weighted_vote([p[va] for p in probs], best_w).argmax(1)
    row_indices = prob_frames[0]["row_index"].to_numpy()
    ensemble_rows = _save_ensemble_artifacts(pred_sets, y_names, probability_labels, folds, row_indices, final_dir)
    ensemble_frame = pd.DataFrame([{k: v for k, v in row.items() if k != "fold_scores"}
                                   for row in ensemble_rows])
    ensemble_frame.to_csv(final_dir / "ensemble_comparison.csv", index=False)
    ensemble_fold_rows = [{"model": row["model"], **score}
                          for row in ensemble_rows for score in row["fold_scores"]]
    all_folds = pd.concat([pd.read_csv(final_dir / "fold_comparison.csv"),
                           pd.read_csv(PHASE3 / "comparison/diagnostic/fold_comparison.csv"),
                           pd.DataFrame(ensemble_fold_rows)], ignore_index=True)
    all_folds.to_csv(final_dir / "fold_comparison_all.csv", index=False)
    primary = pd.concat([summary, ensemble_frame], ignore_index=True)
    primary.to_csv(final_dir / "phase3_model_comparison_all.csv", index=False)
    for metric in ("accuracy", "balanced_accuracy", "f1_macro"):
        fig, ax = plt.subplots(figsize=(11, 5)); sns.barplot(data=primary, x="model", y=metric, ax=ax, color="#3478a8")
        ax.set(title=f"Phase 3 OOF {metric.replace('_', ' ').title()}", ylabel=metric); ax.tick_params(axis="x", rotation=30); fig.tight_layout(); fig.savefig(final_dir / f"phase3_{metric}_comparison.png", dpi=220); plt.close(fig)
    compute_rows = []
    for model_name, root in (("Full fine-tuning", PHASE3 / "full_finetuning"),
                             ("LoRA initial LR diagnostic", PHASE3 / "lora"),
                             ("LoRA tuned LR (earlier)", PHASE3 / "lora_lr_tuned"),
                             ("LoRA final", PHASE3 / "lora_final")):
        for fold in range(1, 6):
            summary_path = root / f"fold_{fold}/training_summary.json"
            if summary_path.exists():
                s = json.loads(summary_path.read_text(encoding="utf-8"))
                compute_rows.append({"model": model_name, "fold": fold,
                    "training_seconds": s.get("training_seconds"),
                    "peak_cuda_memory_mib": s.get("peak_cuda_memory_bytes", 0) / 2**20,
                    "accuracy": s.get("accuracy"), "balanced_accuracy": s.get("balanced_accuracy"),
                    "f1_macro": s.get("f1_macro")})
    emb_log = json.loads((PHASE3 / "frozen_embedding/logs/frozen_embedding.log").read_text(encoding="utf-8"))
    compute_rows.append({"model": "Frozen embedding extraction", "fold": "all", "training_seconds": emb_log["total_seconds"], "peak_cuda_memory_mib": np.nan})
    compute = pd.DataFrame(compute_rows)
    compute.to_csv(final_dir / "training_compute_summary.csv", index=False)

    _save_mean_curves([("full_finetuning", PHASE3 / "full_finetuning"),
                       ("lora_initial_diagnostic", PHASE3 / "lora"),
                       ("lora_tuned_earlier", PHASE3 / "lora_lr_tuned"),
                       ("lora_final", PHASE3 / "lora_final")], PHASE3)

    # Fold-level mean/std make variability visible alongside pooled OOF metrics.
    fold_table = pd.read_csv(final_dir / "fold_comparison_all.csv")
    fold_stats = fold_table.groupby("model")[list(("accuracy", "balanced_accuracy", "f1_macro"))].agg(["mean", "std"])
    fold_stats.columns = [f"{metric}_{stat}" for metric, stat in fold_stats.columns]
    fold_stats.reset_index().to_csv(final_dir / "fold_metric_mean_std.csv", index=False)
    fold_stats_plot = fold_stats.reset_index()
    for metric in ("accuracy", "balanced_accuracy", "f1_macro"):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(fold_stats_plot.model, fold_stats_plot[f"{metric}_mean"],
               yerr=fold_stats_plot[f"{metric}_std"], capsize=4, color="#3478a8")
        ax.set(title=f"Five-fold {metric.replace('_', ' ')} mean ± SD", ylabel=metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=30); fig.tight_layout()
        fig.savefig(final_dir / f"five_fold_{metric}_mean_std.png", dpi=220); plt.close(fig)

    # Cost/performance figures only use observed measurements; methods without measured
    # training time or GPU memory are omitted from those figures and remain NA in CSV.
    cost_summary = compute.groupby("model", as_index=False).agg(
        training_seconds_mean=("training_seconds", "mean"),
        training_seconds_std=("training_seconds", "std"),
        peak_cuda_memory_mib_mean=("peak_cuda_memory_mib", "mean"),
        peak_cuda_memory_mib_max=("peak_cuda_memory_mib", "max"))
    cost_summary.to_csv(final_dir / "training_compute_mean_std.csv", index=False)
    for metric, title, ylabel in (("training_seconds_mean", "Mean fine-tuning time per fold", "Seconds per fold"),
                                  ("peak_cuda_memory_mib_mean", "Peak CUDA allocation by method", "MiB")):
        observed = cost_summary.dropna(subset=[metric])
        if metric == "training_seconds_mean":
            observed = observed[observed.model != "Frozen embedding extraction"]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(observed.model, observed[metric], color="#3478a8")
        ax.set(title=title, ylabel=ylabel); ax.tick_params(axis="x", rotation=25)
        fig.tight_layout(); fig.savefig(final_dir / f"{metric}.png", dpi=220); plt.close(fig)

    # Total elapsed training/extraction time over the complete five-fold experiment.
    totals = compute.groupby("model", as_index=False).agg(
        total_five_fold_seconds=("training_seconds", "sum"),
        peak_cuda_memory_mib=("peak_cuda_memory_mib", "max"))
    totals.to_csv(final_dir / "five_fold_compute_totals.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(totals.model, totals.total_five_fold_seconds, color="#3478a8")
    ax.set(title="Total measured runtime by method", ylabel="Seconds over all five folds")
    ax.tick_params(axis="x", rotation=25); fig.tight_layout()
    fig.savefig(final_dir / "total_five_fold_runtime.png", dpi=220); plt.close(fig)

    # Transformer total/trainable parameter counts are read from saved checkpoints.
    # Baseline and frozen classifier parameter files were not persisted, so those stay NA.
    ft_total, _ = _parameter_counts(PHASE3 / "full_finetuning")
    lora_total_file, lora_trainable = _parameter_counts(PHASE3 / "lora_final")
    parameter_rows = [
        {"model": "TF-IDF + Logistic Regression", "total_parameters": np.nan, "trainable_parameters": np.nan},
        {"model": "Frozen DeBERTa + Logistic Regression", "total_parameters": np.nan, "trainable_parameters": np.nan},
        {"model": "DeBERTa Full Fine-tuning", "total_parameters": ft_total, "trainable_parameters": ft_total},
        {"model": "DeBERTa LoRA (final)", "total_parameters": ft_total or lora_total_file,
         "trainable_parameters": lora_trainable},
    ]
    parameter_frame = pd.DataFrame(parameter_rows)
    parameter_frame.to_csv(final_dir / "parameter_counts.csv", index=False)
    observed_parameters = parameter_frame.dropna(subset=["trainable_parameters"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(observed_parameters.model, observed_parameters.trainable_parameters, color="#3478a8")
    ax.set_yscale("log"); ax.set(title="Trainable parameters by Transformer method",
                                 ylabel="Trainable parameters (log scale)")
    ax.tick_params(axis="x", rotation=20); fig.tight_layout()
    fig.savefig(final_dir / "trainable_parameter_comparison.png", dpi=220); plt.close(fig)

    report = [
        "# Phase 3 — Transformer GPU experiment report", "",
        "## Environment", "",
        "- Conda: `name-that-llm-gpu`; Python 3.12.14.",
        "- NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB; PyTorch 2.11.0+cu128, CUDA runtime 12.8.",
        "- Model/tokenizer: `microsoft/deberta-v3-small`; local cached weights used during training.",
        "- Dataset: 2,699 rows, 150 prompt groups, 18 classes; all comparisons use the saved five-fold `StratifiedGroupKFold` assignments.",
        "- Maximum observed tokenizer length: 351; runs used max_length 384. Full fine-tuning used batch 4, accumulation 2, FP16 autocast, gradient checkpointing. LoRA used batch 4, accumulation 2, FP16.", "",
        "## OOF model comparison", "",
        "Pooled out-of-fold predictions are aligned to the same saved five-fold group split.", "",
        "| Model | Accuracy | Balanced accuracy | Macro F1 |", "|---|---:|---:|---:|",
    ]
    display_rows = pd.concat([summary, ensemble_frame], ignore_index=True)
    for row in display_rows.itertuples(index=False): report.append(f"| {row.model} | {row.accuracy:.4f} | {row.balanced_accuracy:.4f} | {row.f1_macro:.4f} |")
    report += ["", "## Fold spread and compute", "", "Fold scores are in `comparison/final/fold_comparison_all.csv`; Transformer per-fold loss curves, checkpoints, timing and peak CUDA allocation are under each model's `fold_*/` directory. `training_compute_summary.csv` consolidates runtime and peak memory. Frozen embedding fold scores and extraction timing are under `frozen_embedding/results/` and `frozen_embedding/logs/`.", "",
               "## Fold variation", "",
               "| Model | Accuracy mean ± SD | Balanced accuracy mean ± SD | Macro F1 mean ± SD |",
               "|---|---:|---:|---:|"]
    for row in fold_stats.reset_index().itertuples(index=False):
        report.append(f"| {row.model} | {row.accuracy_mean:.4f} ± {row.accuracy_std:.4f} | {row.balanced_accuracy_mean:.4f} ± {row.balanced_accuracy_std:.4f} | {row.f1_macro_mean:.4f} ± {row.f1_macro_std:.4f} |")
    report += ["", "## Runtime, memory and trainable parameters", "",
               "| Method | Measured runtime | Peak CUDA allocation | Trainable parameters |",
               "|---|---:|---:|---:|"]
    compute_lookup = cost_summary.set_index("model")
    parameter_lookup = parameter_frame.set_index("model")
    cost_display = [
        ("Frozen DeBERTa embedding extraction", "Frozen embedding extraction", "Frozen DeBERTa + Logistic Regression"),
        ("Full fine-tuning", "Full fine-tuning", "DeBERTa Full Fine-tuning"),
        ("LoRA final", "LoRA final", "DeBERTa LoRA (final)"),
    ]
    for shown, compute_name, parameter_name in cost_display:
        c = compute_lookup.loc[compute_name]
        if compute_name == "Frozen embedding extraction":
            runtime = f"{c.training_seconds_mean:.1f}s total for extraction + evaluation"
        else:
            seconds = c.training_seconds_mean
            total_seconds = float(compute.loc[compute.model.eq(compute_name), "training_seconds"].sum())
            runtime = f"{seconds:.1f}s/fold; {total_seconds:.1f}s total"
        memory = "unavailable" if pd.isna(c.peak_cuda_memory_mib_mean) else f"{c.peak_cuda_memory_mib_max:.1f} MiB max"
        trainable = parameter_lookup.loc[parameter_name, "trainable_parameters"]
        parameter_text = "unavailable" if pd.isna(trainable) else f"{int(trainable):,}"
        report.append(f"| {shown} | {runtime} | {memory} | {parameter_text} |")
    report += ["", "Fine-tuning runtime excludes the frozen model loading and final report generation. Frozen embedding extraction was timed as one complete five-fold run. Full fine-tuning updated about 141.9M parameters; LoRA trained 235,026 saved adapter/head parameters. Baseline and frozen Logistic Regression parameter counts were not separately persisted.", ""]
    report += ["", "## Error analysis", ""]
    for model_name, matrix_path, class_report_path in (
        ("Frozen DeBERTa + Logistic Regression",
         final_dir / "Frozen DeBERTa + Logistic Regression_confusion_matrix.csv",
         final_dir / "Frozen DeBERTa + Logistic Regression_classification_report.csv"),
        ("DeBERTa LoRA (final)",
         final_dir / "DeBERTa LoRA (final)_confusion_matrix.csv",
         final_dir / "DeBERTa LoRA (final)_classification_report.csv"),
    ):
        matrix = pd.read_csv(matrix_path, index_col=0)
        pairs = [(int(matrix.loc[truth, pred]), str(truth), str(pred))
                 for truth in matrix.index for pred in matrix.columns if truth != pred]
        top_errors = sorted(pairs, reverse=True)[:5]
        class_report = pd.read_csv(class_report_path, index_col=0)
        per_class = class_report.loc[[x for x in labels if x in class_report.index], "f1-score"]
        best = per_class.sort_values(ascending=False).head(3)
        worst = per_class.sort_values().head(3)
        report.append(f"### {model_name}")
        report.append("Most frequent confusions (true → predicted): " + "; ".join(
            f"{truth} → {pred} ({count})" for count, truth, pred in top_errors) + ".")
        report.append("Highest class F1: " + "; ".join(
            f"{name} ({score:.3f})" for name, score in best.items()) + ".")
        report.append("Lowest class F1: " + "; ".join(
            f"{name} ({score:.3f})" for name, score in worst.items()) + ".")
        report.append("")
    report += ["", "## Interpretation and status", "",
               "- Frozen DeBERTa embeddings + Logistic Regression are the best standalone model on these grouped folds. They improve over TF-IDF on balanced accuracy and macro F1.",
               "- Equal soft voting has the highest Macro F1 among the reported ensembles (0.3811); the weighted vote has the highest raw accuracy and balanced accuracy (0.3876 and 0.3875). Treat weighted/stacked ensemble scores as exploratory because nested cross-fitting was not used.",
               "- Full fine-tuning completed five folds without OOM, but scored below the TF-IDF baseline in this 3-epoch configuration.",
               "- The first LoRA run (`outputs/phase3/lora`) used adapter/head LR 2e-5 and produced near-random predictions; it is retained as a diagnostic only.",
               "- The final LoRA run uses adapter LR 1e-4 and classifier head LR 1e-3. It is the primary LoRA result; earlier tuned and initial diagnostic runs are retained separately.",
               "- Equal soft voting uses only per-row OOF probabilities. The weighted vote and stacking summaries are exploratory: their meta fitting uses OOF features whose base models may have trained on another outer fold, so nested cross-fitting would be needed for a strict leakage-free ensemble estimate.",
               "- No test-label or validation-label fitting is used for base models. Model selection comparisons are exploratory on the same cross-validation set and should be confirmed with a later holdout or Kaggle score.", "",
               "- Fine-tuning curves are fold-specific; mean curves align on epoch number and report mean ± one standard deviation. `training_seconds_mean.png` compares mean fine-tuning time per fold, while `total_five_fold_runtime.png` compares complete-run totals, including frozen feature extraction. Frozen extraction time is the measured complete five-fold extraction total. CUDA memory is shown only where measured; unavailable values are not estimated.",
               "- During LoRA adapter saving, PEFT emitted non-fatal warnings that a remote base config could not be queried (`WinError 10013`). The configured local cached model was used, all five folds completed, and the adapters and OOF files were saved.", "",
               "## Files", "",
               "- `comparison/final/phase3_model_comparison_all.csv`, `fold_comparison_all.csv`, `fold_metric_mean_std.csv`, model/fold confusion matrices, per-class metric charts, class reports, cost summaries and metric plots.",
               "- `frozen_embedding/`, `full_finetuning/`, `lora/`, `lora_lr_tuned/`, and `lora_final/` contain metrics, predictions, configurations, checkpoints/adapters, logs and curves.", ""]
    (PHASE3 / "PHASE3_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return {"comparison": primary.to_dict(orient="records"), "report": str(PHASE3 / "PHASE3_REPORT.md")}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
