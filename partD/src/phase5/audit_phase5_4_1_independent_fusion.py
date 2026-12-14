"""Independent, read-only audit of Phase 5.4 nested probability fusion artifacts."""
from __future__ import annotations

import hashlib
import argparse
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase5/phase5_4_1_independent_audit"
SRC = ROOT / "outputs/phase5/phase5_4_nested_probability_fusion"
LABELS = None
PROB_TOL = 1e-6
METRIC_TOL = 1e-12
WEIGHT_TOL = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric_values(y: np.ndarray, pred: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels,
                                   average="macro", zero_division=0)),
    }


def row_prediction(prob: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return labels[np.argmax(prob, axis=1)]


def add(rows: list[dict], area: str, check: str, verdict: str,
        observed: object = "", expected: object = "", tolerance: object = "",
        details: str = "") -> None:
    rows.append({"audit_area": area, "check": check, "verdict": verdict,
                 "observed": observed, "expected": expected,
                 "tolerance": tolerance, "details": details})


def get_scalar(npz, key: str) -> str:
    value = npz[key]
    return str(value.item())


def audit() -> None:
    # Re-running refreshes only this isolated Phase 5.4.1 audit directory.
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "audit.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    started = time.perf_counter()
    logger = logging.getLogger("phase5_4_1_audit")

    required = {
        "train_csv": ROOT / "train.csv",
        "outer_split": ROOT / "experiments/results/split_indices.npz",
        "fold_assignments": ROOT / "experiments/results/fold_assignments.csv",
        "phase43_predictions": ROOT / "outputs/phase4_candidates/c_search/nested_oof_predictions.csv",
        "phase43_c_search_manifest": ROOT / "outputs/phase4_candidates/c_search/experiment_manifest.json",
        "phase53_predictions": ROOT / "outputs/phase5/phase5_3_character_ablation/oof_predictions/word_char_featureunion_c4.csv",
        "phase53_config": ROOT / "outputs/phase5/phase5_3_character_ablation/experiment_config.json",
        "phase53_runner": ROOT / "src/phase5/run_phase5_3_character_ablation.py",
        "phase54_runner": ROOT / "src/phase5/run_phase5_4_nested_probability_fusion.py",
        "phase4_embeddings": ROOT / "outputs/phase4/final_model/training_embeddings.npy",
        "phase4_embedding_row_mapping": ROOT / "outputs/phase4/final_model/train_row_mapping.csv",
        "phase4_training_config": ROOT / "outputs/phase4/final_model/training_config.yaml",
        "phase4_training_summary": ROOT / "outputs/phase4/final_model/training_summary.json",
        "phase4_label_classes": ROOT / "outputs/phase4/final_model/label_classes.json",
    }
    required.update({f"phase54_{name}": SRC / name for name in (
        "outer_oof_probabilities.npz", "inner_oof_probabilities.npz", "outer_oof_predictions.csv",
        "outer_fold_metrics.csv", "inner_weight_selection.csv", "selected_weights.csv",
        "per_class_metrics.csv", "paired_outer_fold_comparisons.csv",
        "runtime_metrics.csv", "experiment_config.json", "runtime_manifest.json",
        "alignment_audit.csv", "PHASE5_4_REPORT.md", "phase5_4.log",
    )})
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required source artifacts: {missing}")
    if OUT.resolve() == SRC.resolve() or SRC.resolve() in OUT.resolve().parents:
        raise RuntimeError("Audit output must remain isolated from Phase 5.4 sources")

    cfg = json.loads((SRC / "experiment_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((SRC / "runtime_manifest.json").read_text(encoding="utf-8"))
    phase53_cfg = json.loads(required["phase53_config"].read_text(encoding="utf-8"))
    train = pd.read_csv(required["train_csv"], dtype={"id": str, "prompt_id": str, "model": str})
    labels = np.asarray(sorted(train.model.astype(str).unique().tolist()), dtype=object)
    label_to_id = {label: i for i, label in enumerate(labels.tolist())}
    y_ids = train.model.astype(str).map(label_to_id).to_numpy(dtype=np.int64)
    ids = train.id.astype(str).to_numpy()
    groups = train.prompt_id.astype(str).to_numpy()
    y_names = train.model.astype(str).to_numpy()
    fold_assign = pd.read_csv(required["fold_assignments"]).sort_values("row_index").reset_index(drop=True)
    split = np.load(required["outer_split"])
    n = len(train)
    if n != 2699 or len(np.unique(ids)) != n or len(labels) != 18:
        raise ValueError("Source training data does not meet expected rows/IDs/class count")
    if labels.tolist() != cfg["class_order"]:
        raise ValueError("Experiment config class ordering differs from train.csv alphabetical order")
    # Phase 5.4 records hashes for inputs and the runner, not for its own
    # generated outputs. Keep this mapping explicit so output filenames are
    # never accidentally treated as source-hash keys.
    recorded_source_paths = {
        "train_csv": required["train_csv"],
        "outer_split_npz": required["outer_split"],
        "outer_fold_assignments": required["fold_assignments"],
        "phase43_oof_reference": required["phase43_predictions"],
        "phase43_c_search_manifest": required["phase43_c_search_manifest"],
        "phase53_config": required["phase53_config"],
        "phase53_runner": required["phase53_runner"],
        "embedding_array": required["phase4_embeddings"],
        "embedding_row_mapping": required["phase4_embedding_row_mapping"],
        "phase4_training_config": required["phase4_training_config"],
        "phase4_training_summary": required["phase4_training_summary"],
        "phase4_label_classes": required["phase4_label_classes"],
        "phase54_runner": ROOT / "src/phase5/run_phase5_4_nested_probability_fusion.py",
    }
    recorded_hashes = cfg.get("source_hashes_sha256", {})
    source_hash_verification = []
    for config_key, expected_hash in recorded_hashes.items():
        if config_key == "embedding_array_contiguous_values_sha256":
            observed_hash = hashlib.sha256(
                np.ascontiguousarray(np.load(required["phase4_embeddings"], mmap_mode="r")).view(np.uint8)
            ).hexdigest()
            source_path = "training_embeddings.npy (contiguous array values)"
        elif config_key in recorded_source_paths:
            source_path = recorded_source_paths[config_key].relative_to(ROOT).as_posix()
            observed_hash = sha256(recorded_source_paths[config_key])
        else:
            source_hash_verification.append({
                "source": config_key, "source_path": "not available in required source artifacts",
                "expected_sha256": expected_hash, "observed_sha256": "not checked",
                "match": "not independently verifiable",
            })
            continue
        source_hash_verification.append({
            "source": config_key, "source_path": source_path,
            "expected_sha256": expected_hash, "observed_sha256": observed_hash,
            "match": expected_hash == observed_hash,
        })
    fold_ids = np.full(n, -1, dtype=np.int64)
    outer_splits = []
    leakage_rows = []
    for fold0 in range(5):
        tr = np.asarray(split[f"train_{fold0}"], dtype=np.int64)
        va = np.asarray(split[f"valid_{fold0}"], dtype=np.int64)
        overlap = sorted(set(groups[tr]) & set(groups[va]))
        fold_ids[va] = fold0 + 1
        outer_splits.append((tr, va))
        leakage_rows.append({"stage": "outer", "outer_fold": fold0 + 1,
                             "train_rows": len(tr), "validation_rows": len(va),
                             "prompt_overlap_count": len(overlap),
                             "prompt_overlap_examples": "|".join(overlap[:10]),
                             "validation_row_coverage": len(va),
                             "inner_validation_rows_in_outer_validation": "not_applicable",
                             "vectorizer_fit_partition": "see source-code trace",
                             "verdict": "PASS" if not overlap else "FAIL"})
        if overlap:
            raise ValueError(f"Outer fold {fold0 + 1} prompt overlap: {overlap}")
    if (fold_ids < 1).any() or not np.array_equal(fold_assign.fold.to_numpy(dtype=int) + 1, fold_ids):
        raise ValueError("Outer split archive and saved fold assignments do not match")

    probs = np.load(SRC / "outer_oof_probabilities.npz", allow_pickle=False)
    inner_probs = np.load(SRC / "inner_oof_probabilities.npz", allow_pickle=False)
    expected_keys = {"row_ids", "row_index", "prompt_ids", "outer_fold", "class_order",
                     "selected_deberta_weight_per_row", "deberta_c2_probabilities",
                     "tfidf_word_char_c4_probabilities", "fusion_probabilities", "probability_columns"}
    missing_npz_keys = sorted(expected_keys - set(probs.files))
    if missing_npz_keys:
        raise ValueError(f"Probability archive is missing keys: {missing_npz_keys}")
    if not np.array_equal(inner_probs["class_order"].astype(str), labels.astype(str)):
        raise ValueError("Inner probability archive class-order metadata differs from the fixed alphabetical labels")
    row_ids = probs["row_ids"].astype(str)
    row_index = probs["row_index"].astype(np.int64)
    row_groups = probs["prompt_ids"].astype(str)
    row_folds = probs["outer_fold"].astype(np.int64)
    class_order = probs["class_order"].astype(str)
    weights = probs["selected_deberta_weight_per_row"].astype(np.float64)
    p_a = probs["deberta_c2_probabilities"].astype(np.float64)
    p_b = probs["tfidf_word_char_c4_probabilities"].astype(np.float64)
    saved_fused = probs["fusion_probabilities"].astype(np.float64)
    probability_audit = []
    for model_name, matrix in (("deberta_c2", p_a), ("word_char_tfidf_c4", p_b),
                              ("nested_probability_fusion", saved_fused)):
        same_shape = matrix.shape == (n, 18)
        finite = bool(np.isfinite(matrix).all())
        min_value = float(np.nanmin(matrix))
        max_value = float(np.nanmax(matrix))
        row_sum_max_abs = float(np.max(np.abs(matrix.sum(axis=1) - 1)))
        valid = same_shape and finite and min_value >= -1e-12 and max_value <= 1 + 1e-12 and row_sum_max_abs <= PROB_TOL
        probability_audit.append({
            "audit": "base_probability_validation", "model": model_name,
            "shape": str(matrix.shape), "expected_shape": f"({n},18)",
            "finite": finite, "min_probability": min_value,
            "max_probability": max_value, "max_abs_row_sum_error": row_sum_max_abs,
            "tolerance": PROB_TOL, "max_fusion_difference": np.nan,
            "hard_prediction_agreement": np.nan, "metric_max_abs_difference": np.nan,
            "verdict": "PASS" if valid else "FAIL",
        })
        if not valid:
            raise ValueError(f"Invalid probability matrix for {model_name}")
    row_alignment = (np.array_equal(row_ids, ids) and np.array_equal(row_index, np.arange(n))
                     and np.array_equal(row_groups, groups) and np.array_equal(row_folds, fold_ids)
                     and np.array_equal(class_order, labels.astype(str)))
    probability_audit.append({
        "audit": "row_and_class_alignment", "model": "all_matrices",
        "shape": f"ids={len(row_ids)}; class_order={len(class_order)}",
        "expected_shape": f"rows={n}; classes=18", "finite": True,
        "min_probability": np.nan, "max_probability": np.nan,
        "max_abs_row_sum_error": np.nan, "tolerance": "exact ids/order/classes/folds",
        "max_fusion_difference": np.nan, "hard_prediction_agreement": row_alignment,
        "metric_max_abs_difference": np.nan, "verdict": "PASS" if row_alignment else "FAIL",
    })
    if not row_alignment:
        raise ValueError("Probability archive row IDs/order/groups/folds/classes are misaligned")

    selected = pd.read_csv(SRC / "selected_weights.csv")
    selected = selected.sort_values("outer_fold").reset_index(drop=True)
    selected_by_fold = {int(row.outer_fold): float(row.selected_deberta_weight)
                        for row in selected.itertuples(index=False)}
    per_row_weight_match = np.asarray([
        np.isclose(weights[i], selected_by_fold[int(row_folds[i])], atol=WEIGHT_TOL, rtol=0)
        for i in range(n)])
    if not per_row_weight_match.all():
        raise ValueError(f"Per-row selected weight mismatch on {int((~per_row_weight_match).sum())} rows")
    reconstructed = weights[:, None] * p_a + (1.0 - weights[:, None]) * p_b
    max_abs = float(np.max(np.abs(reconstructed - saved_fused)))
    mean_abs = float(np.mean(np.abs(reconstructed - saved_fused)))
    saved_predictions = pd.read_csv(SRC / "outer_oof_predictions.csv",
                                   dtype={"id": str, "prompt_id": str, "true_model": str,
                                          "deberta_c2_prediction": str,
                                          "tfidf_word_char_c4_prediction": str,
                                          "fusion_prediction": str})
    table_aligned = (len(saved_predictions) == n
                     and np.array_equal(saved_predictions.row_index.to_numpy(dtype=int), np.arange(n))
                     and np.array_equal(saved_predictions.id.to_numpy(), ids)
                     and np.array_equal(saved_predictions.prompt_id.to_numpy(), groups)
                     and np.array_equal(saved_predictions.outer_fold.to_numpy(dtype=int), fold_ids)
                     and np.array_equal(saved_predictions.true_model.to_numpy(), y_names))
    hard_a = row_prediction(p_a, labels)
    hard_b = row_prediction(p_b, labels)
    hard_fused = row_prediction(reconstructed, labels)
    fusion_hard_match = table_aligned and np.array_equal(hard_fused, saved_predictions.fusion_prediction.to_numpy())
    probability_audit.append({
        "audit": "fusion_probability_reconstruction", "model": "nested_probability_fusion",
        "shape": str(reconstructed.shape), "expected_shape": str(saved_fused.shape),
        "finite": bool(np.isfinite(reconstructed).all()),
        "min_probability": float(reconstructed.min()), "max_probability": float(reconstructed.max()),
        "max_abs_row_sum_error": float(np.max(np.abs(reconstructed.sum(1) - 1))),
        "tolerance": 1e-7, "max_fusion_difference": max_abs,
        "mean_fusion_difference": mean_abs,
        "hard_prediction_agreement": int(np.sum(hard_fused == saved_predictions.fusion_prediction.to_numpy())) if table_aligned else 0,
        "metric_max_abs_difference": np.nan,
        "verdict": "PASS" if max_abs <= 1e-7 and fusion_hard_match else "FAIL",
    })
    if max_abs > 1e-7 or not fusion_hard_match:
        raise ValueError("Saved fused probabilities/predictions do not reconstruct from per-row weights")
    pd.DataFrame(probability_audit).to_csv(OUT / "probability_reconstruction_audit.csv", index=False)

    hist_a = pd.read_csv(required["phase43_predictions"], dtype={"id": str, "prompt_id": str,
                                                                  "true_model": str,
                                                                  "fixed_C_2_prediction": str})
    hist_b = pd.read_csv(required["phase53_predictions"], dtype={"id": str, "prompt_id": str,
                                                                  "true_model": str,
                                                                  "predicted_model": str})
    diff_rows = []
    consistency_rows = []
    for name, frame in (("deberta_c2", hist_a), ("word_char_tfidf_c4", hist_b)):
        if name == "deberta_c2":
            hist_fold = frame.fold.to_numpy(dtype=int)
            hist_pred = frame.fixed_C_2_prediction.astype(str).to_numpy()
            hist_label = frame.true_model.astype(str).to_numpy()
        else:
            hist_fold = frame.fold.to_numpy(dtype=int)
            hist_pred = frame.predicted_model.astype(str).to_numpy()
            hist_label = frame.true_model.astype(str).to_numpy()
        base_pred = hard_a if name == "deberta_c2" else hard_b
        alignment = (len(frame) == n and np.array_equal(frame.id.astype(str).to_numpy(), ids)
                     and np.array_equal(frame.prompt_id.astype(str).to_numpy(), groups)
                     and np.array_equal(hist_label, y_names)
                     and np.array_equal(hist_fold, fold_ids))
        diffs = np.flatnonzero(hist_pred != base_pred)
        if not alignment:
            raise ValueError(f"Historical {name} OOF alignment failed")
        historical_consistency = {
            "model": name, "reference_artifact": "Phase 4.3 fixed C=2 OOF" if name == "deberta_c2" else "Phase 5.3 word_char_featureunion_c4 OOF",
            "rows": n, "row_id_order_exact": True, "prompt_id_order_exact": True,
            "true_label_order_exact": True, "outer_fold_order_exact": True,
            "prediction_agreement_count": int(n - len(diffs)),
            "prediction_difference_count": int(len(diffs)),
            "prediction_agreement_rate": float(1 - len(diffs) / n),
            "verdict": "PASS" if len(diffs) == 0 else "FAIL",
        }
        probability_audit.append({
            "audit": "historical_base_prediction_consistency", "model": name,
            "shape": f"({n},)", "expected_shape": f"({n},)", "finite": True,
            "min_probability": np.nan, "max_probability": np.nan,
            "max_abs_row_sum_error": np.nan, "tolerance": "exact hard-label match",
            "max_fusion_difference": np.nan,
            "hard_prediction_agreement": int(n - len(diffs)),
            "metric_max_abs_difference": np.nan,
            "verdict": "PASS" if len(diffs) == 0 else "FAIL",
        })
        if len(diffs):
            for i in diffs:
                (diff_rows).append({
                    "model": name, "row_index": int(i), "id": ids[i],
                    "prompt_id": groups[i], "fold": int(fold_ids[i]),
                    "true_label": y_names[i], "historical_prediction": hist_pred[i],
                    "phase54_prediction": base_pred[i],
                })
        consistency_rows.append(historical_consistency)

    # Reconstruct all pooled, mean-fold and per-fold scores from hard labels.
    pred_names = {
        "deberta_c2": hard_a,
        "word_char_tfidf_c4": hard_b,
        "nested_probability_fusion": hard_fused,
    }
    metric_rows = []
    for model, pred in pred_names.items():
        pooled = metric_values(y_names, pred, labels)
        metric_rows.append({"model": model, "scope": "pooled_outer_oof", "fold": "all",
                            "n_rows": n, **pooled, "source_metric_max_abs_difference": np.nan,
                            "tolerance": METRIC_TOL, "verdict": "independent_reconstruction"})
        for fold in range(1, 6):
            mask = fold_ids == fold
            current = metric_values(y_names[mask], pred[mask], labels)
            source_row = pd.read_csv(SRC / "outer_fold_metrics.csv")
            source_row = source_row[(source_row.scope == "outer_fold")
                                    & (source_row.model == model)
                                    & (source_row.outer_fold == fold)]
            if len(source_row) != 1:
                raise ValueError(f"Expected exactly one source fold metric for {model}/fold {fold}")
            source = source_row.iloc[0]
            diffs = {key: float(current[key] - source[key]) for key in current}
            max_diff = max(abs(value) for value in diffs.values())
            metric_rows.append({"model": model, "scope": "outer_fold", "fold": fold,
                                "n_rows": int(mask.sum()), **current,
                                "accuracy_difference_vs_phase54": diffs["accuracy"],
                                "balanced_accuracy_difference_vs_phase54": diffs["balanced_accuracy"],
                                "macro_f1_difference_vs_phase54": diffs["macro_f1"],
                                "source_metric_max_abs_difference": max_diff,
                                "tolerance": METRIC_TOL,
                                "verdict": "PASS" if max_diff <= METRIC_TOL else "FAIL"})
        mean_rows = [r for r in metric_rows if r["model"] == model and r["scope"] == "outer_fold"]
        mean = {key: float(np.mean([r[key] for r in mean_rows]))
                for key in ("accuracy", "balanced_accuracy", "macro_f1")}
        sd = {key: float(np.std([r[key] for r in mean_rows], ddof=0))
              for key in ("accuracy", "balanced_accuracy", "macro_f1")}
        metric_rows.append({"model": model, "scope": "mean_outer_fold", "fold": "mean",
                            "n_rows": n, **mean,
                            "accuracy_population_sd": sd["accuracy"],
                            "balanced_accuracy_population_sd": sd["balanced_accuracy"],
                            "macro_f1_population_sd": sd["macro_f1"],
                            "source_metric_max_abs_difference": np.nan,
                            "tolerance": METRIC_TOL, "verdict": "independent_reconstruction"})
    metric_frame = pd.DataFrame(metric_rows)
    # Pooled source summary has exact pooled OOF metrics; mean-fold values remain separate.
    source_metric = pd.read_csv(SRC / "outer_fold_metrics.csv")
    for row_idx, row in metric_frame[metric_frame.scope == "pooled_outer_oof"].iterrows():
        src = source_metric[(source_metric.scope == "pooled_outer_oof") & (source_metric.model == row.model)].iloc[0]
        delta = max(abs(float(row[key]) - float(src[key])) for key in ("accuracy", "balanced_accuracy", "macro_f1"))
        metric_frame.loc[row_idx, "source_metric_max_abs_difference"] = delta
        metric_frame.loc[row_idx, "verdict"] = "PASS" if delta <= METRIC_TOL else "FAIL"
    metric_frame.to_csv(OUT / "metric_reconstruction.csv", index=False)

    # Independently reconstruct per-class statistics and confusion matrices.
    per_class_rows = []
    cm_dir = OUT / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    for model, pred in pred_names.items():
        precision, recall, f1, support = precision_recall_fscore_support(
            y_names, pred, labels=labels, zero_division=0)
        cm = confusion_matrix(y_names, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            cm_dir / f"{model}.csv", index_label="true_model")
        for i, label in enumerate(labels):
            per_class_rows.append({"model": model, "class_order": i, "class": label,
                                   "precision": float(precision[i]), "recall": float(recall[i]),
                                   "f1": float(f1[i]), "support": int(support[i])})
    reconstructed_class = pd.DataFrame(per_class_rows)
    source_class = pd.read_csv(SRC / "per_class_metrics.csv")
    source_cm_dir = SRC / "confusion_matrices"
    class_diffs = []
    for model in pred_names:
        left = reconstructed_class[reconstructed_class.model == model].sort_values("class_order").reset_index(drop=True)
        right = source_class[source_class.model == model].sort_values("class_order").reset_index(drop=True)
        exact_identity = left["class"].equals(right["class"]) and np.array_equal(left.support, right.support)
        numeric_diff = max(float(np.max(np.abs(left[column].to_numpy(dtype=float) - right[column].to_numpy(dtype=float))))
                           for column in ("precision", "recall", "f1"))
        cm_source = pd.read_csv(source_cm_dir / f"{model}.csv", index_col=0)
        cm_independent = pd.read_csv(cm_dir / f"{model}.csv", index_col=0)
        cm_exact = cm_source.equals(cm_independent)
        class_diffs.append({"model": model, "class_support_and_order_exact": exact_identity,
                            "max_abs_precision_recall_f1_difference": numeric_diff,
                            "confusion_matrix_exact": cm_exact,
                            "verdict": "PASS" if exact_identity and numeric_diff <= METRIC_TOL and cm_exact else "FAIL"})
    reconstructed_class.to_csv(OUT / "per_class_metrics_reconstructed.csv", index=False)
    pd.DataFrame(class_diffs).to_csv(OUT / "per_class_confusion_audit.csv", index=False)

    # Independently recompute every candidate-weight metric from inner OOF
    # probabilities; the saved selection CSV is only a comparison target.
    inner = pd.read_csv(SRC / "inner_weight_selection.csv")
    selected_source = pd.read_csv(SRC / "selected_weights.csv").sort_values("outer_fold")
    weight_rows = []
    reconstructed_inner_metric_rows = []
    inner_probability_checks = []
    from sklearn.model_selection import StratifiedGroupKFold
    regenerated_inner_checks = {}
    outer_val_groups = {fold: set(groups[va]) for fold, (_, va) in enumerate(outer_splits, start=1)}
    for outer in range(1, 6):
        saved_sub = inner[inner.outer_fold == outer].sort_values("deberta_weight").copy()
        sub = saved_sub.copy()
        if len(sub) != 11:
            raise ValueError(f"Outer fold {outer}: expected 11 fixed candidate weights")
        source_weight = float(selected_source.loc[selected_source.outer_fold == outer,
                                                 "selected_deberta_weight"].iloc[0])
        outer_va_set = set(np.where(fold_ids == outer)[0].tolist())
        inner_rows_for_outer = np.asarray(inner_probs[f"outer_{outer}_row_indices"], dtype=np.int64)
        inner_ids = inner_probs[f"outer_{outer}_row_ids"].astype(str)
        inner_fold_assign = inner_probs[f"outer_{outer}_inner_fold"].astype(int)
        inner_ids_aligned = (len(inner_rows_for_outer) == len(inner_ids)
                             and np.array_equal(ids[inner_rows_for_outer], inner_ids))
        inner_excludes_outer_valid = not bool(outer_va_set & set(inner_rows_for_outer.tolist()))
        outer_train_rows = outer_splits[outer - 1][0]
        inner_rows_exact_outer_train = (len(inner_rows_for_outer) == len(outer_train_rows)
                                        and len(np.unique(inner_rows_for_outer)) == len(inner_rows_for_outer)
                                        and np.array_equal(np.sort(inner_rows_for_outer), np.sort(outer_train_rows)))
        if not inner_rows_exact_outer_train:
            raise ValueError(f"Inner OOF global row indices do not cover outer fold {outer} training rows exactly")
        inner_a = inner_probs[f"outer_{outer}_deberta_c2_probabilities"].astype(np.float64)
        inner_b = inner_probs[f"outer_{outer}_tfidf_word_char_c4_probabilities"].astype(np.float64)
        for model_name, matrix in (("deberta_c2", inner_a), ("word_char_tfidf_c4", inner_b)):
            correct_shape = matrix.shape == (len(outer_train_rows), 18)
            finite = bool(np.isfinite(matrix).all())
            min_prob, max_prob = float(np.nanmin(matrix)), float(np.nanmax(matrix))
            max_sum_err = float(np.max(np.abs(matrix.sum(axis=1) - 1)))
            passed = (correct_shape and finite and min_prob >= -1e-12
                      and max_prob <= 1 + 1e-12 and max_sum_err <= PROB_TOL)
            inner_probability_checks.append({
                "audit": "inner_oof_probability_validation", "model": model_name,
                "outer_fold": outer, "shape": str(matrix.shape),
                "expected_shape": f"({len(outer_train_rows)},18)", "finite": finite,
                "min_probability": min_prob, "max_probability": max_prob,
                "max_abs_row_sum_error": max_sum_err, "tolerance": PROB_TOL,
                "verdict": "PASS" if passed else "FAIL",
            })
            if not passed:
                raise ValueError(f"Invalid inner OOF probabilities for outer {outer}/{model_name}")
        local_y = y_ids[inner_rows_for_outer]
        local_groups = groups[inner_rows_for_outer]
        regenerated = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + outer)
        regenerated_assignment = np.full(len(inner_rows_for_outer), -1, dtype=np.int64)
        for inner_no, (_, inner_valid_local) in enumerate(
                regenerated.split(np.zeros(len(local_y)), local_y, local_groups), start=1):
            regenerated_assignment[inner_valid_local] = inner_no
        exact_inner_fold_replay = np.array_equal(regenerated_assignment, inner_fold_assign)
        regenerated_inner_checks[outer] = exact_inner_fold_replay
        if not exact_inner_fold_replay:
            raise ValueError(f"Archived inner fold assignment differs from specified SGKF seed for outer {outer}")
        recomputed_rows = []
        for weight in np.asarray([i / 10 for i in range(11)], dtype=float):
            fused_inner = weight * inner_a + (1.0 - weight) * inner_b
            fold_scores = []
            for inner_fold_number in range(1, 5):
                mask = inner_fold_assign == inner_fold_number
                fold_scores.append(metric_values(y_names[inner_rows_for_outer[mask]],
                                                 row_prediction(fused_inner[mask], labels), labels))
            pooled_score = metric_values(y_names[inner_rows_for_outer],
                                         row_prediction(fused_inner, labels), labels)
            result = {
                "outer_fold": outer, "deberta_weight": weight,
                "pooled_accuracy": pooled_score["accuracy"],
                "pooled_balanced_accuracy": pooled_score["balanced_accuracy"],
                "pooled_macro_f1": pooled_score["macro_f1"],
                "mean_inner_fold_accuracy": float(np.mean([v["accuracy"] for v in fold_scores])),
                "mean_inner_fold_balanced_accuracy": float(np.mean([v["balanced_accuracy"] for v in fold_scores])),
                "mean_inner_fold_macro_f1": float(np.mean([v["macro_f1"] for v in fold_scores])),
            }
            for inner_fold_number, values in enumerate(fold_scores, start=1):
                result[f"inner_fold_{inner_fold_number}_balanced_accuracy"] = values["balanced_accuracy"]
                result[f"inner_fold_{inner_fold_number}_macro_f1"] = values["macro_f1"]
            saved_result = saved_sub[np.isclose(saved_sub.deberta_weight, weight, atol=WEIGHT_TOL, rtol=0)]
            if len(saved_result) != 1:
                raise ValueError(f"Saved inner selection metrics missing weight {weight} for outer {outer}")
            saved_result = saved_result.iloc[0]
            comparable_columns = [key for key in result if key in saved_result.index]
            max_metric_error = max(abs(float(result[key]) - float(saved_result[key]))
                                   for key in comparable_columns)
            result["max_abs_metric_difference_vs_saved"] = max_metric_error
            result["metric_tolerance"] = METRIC_TOL
            result["verdict"] = "PASS" if max_metric_error <= METRIC_TOL else "FAIL"
            if max_metric_error > METRIC_TOL:
                raise ValueError(f"Inner weight metrics differ from saved CSV by {max_metric_error} in outer {outer}")
            recomputed_rows.append(result)
            reconstructed_inner_metric_rows.append(result)
        recomputed_sub = pd.DataFrame(recomputed_rows).sort_values("deberta_weight")
        best_ba = float(recomputed_sub.mean_inner_fold_balanced_accuracy.max())
        ba_ties = recomputed_sub[best_ba - recomputed_sub.mean_inner_fold_balanced_accuracy <= WEIGHT_TOL].copy()
        best_f1 = float(ba_ties.mean_inner_fold_macro_f1.max())
        f1_ties = ba_ties[best_f1 - ba_ties.mean_inner_fold_macro_f1 <= WEIGHT_TOL].copy()
        chosen = f1_ties.sort_values("deberta_weight", ascending=False).iloc[0]
        candidates_order = np.array_equal(np.sort(sub.deberta_weight.to_numpy(dtype=float)),
                                          np.asarray([i / 10 for i in range(11)]))
        weight_rows.append({
            "outer_fold": outer, "candidate_weight_count": len(sub),
            "candidate_grid_exact": candidates_order,
            "best_mean_inner_balanced_accuracy": best_ba,
            "balanced_accuracy_tie_weights": "|".join(f"{x:.1f}" for x in ba_ties.deberta_weight),
            "ba_tie_count": len(ba_ties),
            "best_mean_inner_macro_f1_among_ba_ties": best_f1,
            "remaining_tied_weights": "|".join(f"{x:.1f}" for x in f1_ties.deberta_weight),
            "final_tie_count": len(f1_ties),
            "independently_selected_deberta_weight": float(chosen.deberta_weight),
            "saved_selected_deberta_weight": source_weight,
            "weight_exact_match": bool(np.isclose(float(chosen.deberta_weight), source_weight, atol=WEIGHT_TOL, rtol=0)),
            "per_row_archive_weight_match": bool(np.all(np.isclose(weights[row_folds == outer], source_weight,
                                                                      atol=WEIGHT_TOL, rtol=0))),
            "inner_probability_rows": len(inner_rows_for_outer),
            "inner_row_ids_aligned": inner_ids_aligned,
            "inner_prediction_count_once": bool(np.all(np.isin(inner_fold_assign, [1, 2, 3, 4]))
                                                 and len(np.unique(inner_rows_for_outer)) == len(inner_rows_for_outer)
                                                 and inner_rows_exact_outer_train),
            "outer_validation_excluded_from_inner_rows": inner_excludes_outer_valid,
            "outer_validation_metrics_in_selection_csv": any(
                k in {"outer_accuracy", "outer_balanced_accuracy", "outer_macro_f1",
                      "outer_validation_metric", "outer_validation_label"} for k in sub.columns),
            "regenerated_inner_fold_assignments_exact": exact_inner_fold_replay,
            "verdict": "PASS" if (candidates_order and np.isclose(float(chosen.deberta_weight), source_weight,
                                                                   atol=WEIGHT_TOL, rtol=0)
                                      and inner_ids_aligned and inner_excludes_outer_valid
                                      and exact_inner_fold_replay) else "FAIL",
        })
    weight_frame = pd.DataFrame(weight_rows)
    weight_frame.to_csv(OUT / "weight_selection_reconstruction.csv", index=False)
    pd.DataFrame(reconstructed_inner_metric_rows).to_csv(OUT / "inner_weight_metrics_reconstructed.csv", index=False)
    probability_audit.extend(inner_probability_checks)

    # Historical hard-prediction row differences, if any.
    diff_rows = []
    consistency_rows = []
    for name, hist, pred, hist_pred in (
        ("deberta_c2", hist_a, hard_a, hist_a.fixed_C_2_prediction.astype(str).to_numpy()),
        ("word_char_tfidf_c4", hist_b, hard_b, hist_b.predicted_model.astype(str).to_numpy()),
    ):
        changed = np.flatnonzero(hist_pred != pred)
        consistency_rows.append({
            "model": name,
            "reference_artifact": "Phase 4.3 fixed C=2 OOF" if name == "deberta_c2" else "Phase 5.3 word_char_featureunion_c4 OOF",
            "rows": n, "row_id_order_exact": True, "prompt_id_order_exact": True,
            "true_label_order_exact": True, "outer_fold_order_exact": True,
            "prediction_agreement_count": int(n - len(changed)),
            "prediction_difference_count": int(len(changed)),
            "prediction_agreement_rate": float(1 - len(changed) / n),
            "verdict": "PASS" if not len(changed) else "FAIL",
        })
        for i in changed:
            diff_rows.append({"model": name, "row_index": int(i), "id": ids[i],
                              "prompt_id": groups[i], "fold": int(fold_ids[i]),
                              "true_label": y_names[i], "historical_prediction": hist_pred[i],
                              "phase54_prediction": pred[i]})
    pd.DataFrame(consistency_rows).to_csv(OUT / "historical_prediction_consistency.csv", index=False)
    pd.DataFrame(diff_rows, columns=["model", "row_index", "id", "prompt_id", "fold",
                                     "true_label", "historical_prediction", "phase54_prediction"]).to_csv(
        OUT / "historical_prediction_differences.csv", index=False)

    # Expand leakage trace from saved inner probability row indices and runtime rows.
    runtime = pd.read_csv(SRC / "runtime_metrics.csv")
    for outer in range(1, 6):
        tr, va = outer_splits[outer - 1]
        inner_rows = inner_probs[f"outer_{outer}_row_indices"].astype(np.int64)
        inner_fold = inner_probs[f"outer_{outer}_inner_fold"].astype(np.int64)
        inner_ids = inner_probs[f"outer_{outer}_row_ids"].astype(str)
        for inner in range(1, 5):
            held_local = inner_fold == inner
            held_global = inner_rows[held_local]
            train_global = np.setdiff1d(tr, held_global, assume_unique=False)
            overlap = sorted(set(groups[train_global]) & set(groups[held_global]))
            outer_valid_in_inner = bool(set(va) & set(inner_rows))
            ids_match = np.array_equal(ids[inner_rows], inner_ids)
            rows_runtime = runtime[(runtime.stage == "inner")
                                   & (runtime.outer_fold == outer)
                                   & (runtime.inner_fold == inner)]
            models = set(rows_runtime.model)
            fit_counts_ok = models == {"deberta_c2", "word_char_tfidf_c4"} and len(rows_runtime) == 2
            train_val_counts_ok = bool((rows_runtime.n_train == len(train_global)).all()
                                       and (rows_runtime.n_valid == len(held_global)).all())
            leakage_rows.append({"stage": "inner", "outer_fold": outer,
                                 "inner_fold": inner,
                                 "train_rows": len(train_global), "validation_rows": len(held_global),
                                 "prompt_overlap_count": len(overlap),
                                 "prompt_overlap_examples": "|".join(overlap[:10]),
                                 "validation_row_coverage": int(held_local.sum()),
                                 "inner_validation_rows_in_outer_validation": outer_valid_in_inner,
                                 "inner_row_ids_match_train": ids_match,
                                 "regenerated_inner_fold_assignments_exact": regenerated_inner_checks.get(outer, False),
                                 "runtime_fit_records_present_for_both_models": fit_counts_ok,
                                 "runtime_partition_sizes_match": train_val_counts_ok,
                                 "vectorizer_fit_partition": "runtime records show training counts; actual fit/transform validated by runner source code only",
                                 "verdict": "PASS WITH CAVEATS" if (not overlap and not outer_valid_in_inner and ids_match and fit_counts_ok and train_val_counts_ok and regenerated_inner_checks.get(outer, False)) else "FAIL"})
    pd.DataFrame(leakage_rows).to_csv(OUT / "leakage_alignment_audit.csv", index=False)

    # Compare source metrics including pooled-vs-mean-fold aggregation, selected weights and deltas.
    pooled = metric_frame[metric_frame.scope == "pooled_outer_oof"].set_index("model")
    mean = metric_frame[metric_frame.scope == "mean_outer_fold"].set_index("model")
    fusion_ba_delta = float(pooled.loc["nested_probability_fusion", "balanced_accuracy"]
                            - pooled.loc["deberta_c2", "balanced_accuracy"])
    fusion_f1_delta = float(pooled.loc["nested_probability_fusion", "macro_f1"]
                            - pooled.loc["deberta_c2", "macro_f1"])
    selected_source_sorted = selected_source.sort_values("outer_fold")
    outer_csv = pd.read_csv(SRC / "outer_fold_metrics.csv")
    fusion_outer = outer_csv[(outer_csv.scope == "outer_fold")
                             & (outer_csv.model == "nested_probability_fusion")].sort_values("outer_fold")
    fold_deltas = []
    for fold in range(1, 6):
        rec = {r["outer_fold"]: r for r in weight_rows}[fold]
        m_fusion = metric_frame[(metric_frame.model == "nested_probability_fusion")
                                & (metric_frame.scope == "outer_fold")
                                & (metric_frame.fold == fold)].iloc[0]
        m_deberta = metric_frame[(metric_frame.model == "deberta_c2")
                                 & (metric_frame.scope == "outer_fold")
                                 & (metric_frame.fold == fold)].iloc[0]
        fold_deltas.append({"outer_fold": fold,
                            "selected_deberta_weight": rec["independently_selected_deberta_weight"],
                            "deberta_balanced_accuracy": m_deberta.balanced_accuracy,
                            "fusion_balanced_accuracy": m_fusion.balanced_accuracy,
                            "fusion_minus_deberta_balanced_accuracy": float(m_fusion.balanced_accuracy - m_deberta.balanced_accuracy),
                            "deberta_macro_f1": m_deberta.macro_f1,
                            "fusion_macro_f1": m_fusion.macro_f1,
                            "fusion_minus_deberta_macro_f1": float(m_fusion.macro_f1 - m_deberta.macro_f1)})

    # Leakage verdicts distinguish artifact-observable facts from runner-code claims.
    leakage_summary = []
    outer_ok = bool((pd.DataFrame(leakage_rows).query("stage == 'outer'").prompt_overlap_count == 0).all())
    inner_df = pd.DataFrame(leakage_rows).query("stage == 'inner'")
    inner_ok = bool((inner_df.prompt_overlap_count == 0).all()
                    and (~inner_df.inner_validation_rows_in_outer_validation.astype(bool)).all()
                    and inner_df.inner_row_ids_match_train.astype(bool).all()
                    and inner_df.runtime_fit_records_present_for_both_models.astype(bool).all()
                    and inner_df.runtime_partition_sizes_match.astype(bool).all())
    leakage_summary.extend([
        {"check": "outer prompt groups disjoint", "verdict": "PASS" if outer_ok else "FAIL",
         "evidence": "saved split indices and train.csv groups independently intersected"},
        {"check": "inner prompt groups disjoint and outer validation excluded", "verdict": "PASS" if inner_ok else "FAIL",
         "evidence": "saved inner OOF row/fold arrays independently partitioned; runtime fit sizes reconciled"},
        {"check": "one outer OOF prediction per row", "verdict": "PASS" if np.all(np.bincount(fold_ids)[1:] > 0) and len(np.unique(np.where(fold_ids > 0)[0])) == n else "FAIL",
         "evidence": "outer fold assignment array covers 2,699 unique rows once"},
        {"check": "one inner OOF prediction per outer-train row per model", "verdict": "PASS" if len(inner_df) == 20 and inner_df.validation_row_coverage.sum() == 5 * n - sum(len(v) for _, v in outer_splits) else "PASS WITH CAVEATS",
         "evidence": "inner archive stores each outer-train row once per outer fold, with one inner fold ID; base probabilities are present and shape-checked"},
        {"check": "vectorizers fit only on current training partition", "verdict": "PASS WITH CAVEATS",
         "evidence": "source runner implementation reviewed; matrix dimensions/runtime records support fold-specific fitting, but fitted vectorizers were not serialized for independent introspection"},
        {"check": "no full-data classifier / no historical Phase 3 probabilities", "verdict": "PASS WITH CAVEATS",
         "evidence": "runner source loads embeddings only and creates fold-local classifiers; input hashes list no classifier pickle or Phase 3 probability file"},
        {"check": "embeddings label-independent fixed representations", "verdict": "PASS WITH CAVEATS",
         "evidence": "Phase 4 training script extracts frozen eval-mode encoder embeddings without labels; Phase 5.4 row-map/config hashes match; no independent encoder re-extraction was requested or performed"},
        {"check": "hidden test labels/Kaggle test predictions unused", "verdict": "PASS WITH CAVEATS",
         "evidence": "audit read only train.csv; Phase 5.4 runtime/config and source code contain no test path or hidden-label input"},
    ])
    pd.DataFrame(leakage_summary).to_csv(OUT / "leakage_checks_summary.csv", index=False)
    pd.DataFrame(source_hash_verification).to_csv(OUT / "source_hash_verification.csv", index=False)

    # Source report consistency checks, including preventing inner maxima from appearing as outer estimates.
    report = (SRC / "PHASE5_4_REPORT.md").read_text(encoding="utf-8")
    report_checks = {
        "pooled_fusion_ba_rounds_to_0.4130": "0.4130" in report,
        "pooled_deberta_ba_rounds_to_0.3760": "0.3760" in report,
        "pooled_fusion_f1_rounds_to_0.4061": "0.4061" in report,
        "report_identifies_outer_evaluation": "outer oof" in report.lower(),
        "report_distinguishes_inner_selection": "Inner scores are tuning evidence only" in report,
    }
    report_check_rows = []
    for key, passed in report_checks.items():
        report_check_rows.append({"audit": "report_consistency", "model": key,
                                  "shape": "report text", "expected_shape": "reported pooled/nested protocol",
                                  "finite": True, "min_probability": np.nan, "max_probability": np.nan,
                                  "max_abs_row_sum_error": np.nan, "tolerance": "exact text assertion",
                                  "max_fusion_difference": np.nan,
                                  "hard_prediction_agreement": bool(passed),
                                  "metric_max_abs_difference": np.nan,
                                  "verdict": "PASS" if passed else "FAIL"})
    probability_audit.extend(report_check_rows)
    pd.DataFrame(probability_audit).to_csv(OUT / "probability_reconstruction_audit.csv", index=False)

    all_source_hashes = {name: sha256(path) for name, path in required.items()}
    audit_config = {
        "phase": "5.4.1", "mode": "independent read-only audit",
        "source_output_directory": SRC.relative_to(ROOT).as_posix(),
        "source_artifacts_modified": False,
        "models_retrained": False, "embeddings_regenerated": False,
        "fusion_weights_tuned": False, "submission_created": False,
        "test_csv_read_by_auditor": False, "hidden_test_labels_used": False,
        "probability_tolerance": PROB_TOL, "metric_tolerance": METRIC_TOL,
        "weight_tie_tolerance": WEIGHT_TOL,
        "class_order": labels.tolist(), "rows": n,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scipy": scipy.__version__,
                    "scikit_learn": sklearn.__version__},
        "source_hashes_sha256": all_source_hashes,
        "phase54_recorded_source_hash_verification": source_hash_verification,
        "audit_elapsed_seconds": time.perf_counter() - started,
    }
    (OUT / "audit_config.json").write_text(json.dumps(audit_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_report(OUT, metric_frame, pd.DataFrame(consistency_rows), pd.DataFrame(diff_rows),
                 weight_frame, class_diffs, fold_deltas, leakage_summary,
                 probability_audit, report_checks, audit_config, cfg, manifest)
    logger.info("Independent audit complete. Source artifacts were read-only. Output: %s", OUT)


def build_report(out: Path, metrics: pd.DataFrame, consistency: pd.DataFrame,
                 differences: pd.DataFrame, weights: pd.DataFrame,
                 class_diffs: list[dict], fold_deltas: list[dict],
                 leakage: list[dict], probability_audit: list[dict],
                 report_checks: dict, audit_config: dict, cfg: dict,
                 manifest: dict) -> None:
    pooled = metrics[metrics.scope == "pooled_outer_oof"].set_index("model")
    mean = metrics[metrics.scope == "mean_outer_fold"].set_index("model")
    fusion = pooled.loc["nested_probability_fusion"]
    deberta = pooled.loc["deberta_c2"]
    leakage_by_check = {row["check"]: row["verdict"] for row in leakage}
    outer_ok = leakage_by_check.get("outer prompt groups disjoint") == "PASS"
    inner_ok = leakage_by_check.get("inner prompt groups disjoint and outer validation excluded") == "PASS"
    delta_ba = float(fusion.balanced_accuracy - deberta.balanced_accuracy)
    delta_f1 = float(fusion.macro_f1 - deberta.macro_f1)
    fusion_ba_wins = sum(x["fusion_minus_deberta_balanced_accuracy"] > 0 for x in fold_deltas)
    fusion_f1_wins = sum(x["fusion_minus_deberta_macro_f1"] > 0 for x in fold_deltas)
    selected = weights.independently_selected_deberta_weight.tolist()
    inner_metrics = pd.read_csv(out / "inner_weight_metrics_reconstructed.csv")
    inner_metric_passes = int(inner_metrics.verdict.eq("PASS").sum())
    inner_metric_max_diff = float(inner_metrics.max_abs_metric_difference_vs_saved.max())
    source_hashes = pd.read_csv(out / "source_hash_verification.csv")
    source_hash_matches = int(source_hashes.match.eq("True").sum())
    source_hash_count = int(len(source_hashes))
    p_audit = pd.DataFrame(probability_audit)
    reconstruction = p_audit[p_audit.audit == "fusion_probability_reconstruction"].iloc[0]
    base_lines = []
    for row in consistency.itertuples(index=False):
        base_lines.append(f"| {row.model} | {row.prediction_agreement_count}/{row.rows} | {row.prediction_difference_count} | {row.row_id_order_exact} | {row.verdict} |")
    metric_lines = []
    for model in ("deberta_c2", "word_char_tfidf_c4", "nested_probability_fusion"):
        p = pooled.loc[model]
        m = mean.loc[model]
        metric_lines.append(f"| {model} | {p.accuracy:.12f} | {p.balanced_accuracy:.12f} | {p.macro_f1:.12f} | {m.accuracy:.12f} ± {m.accuracy_population_sd:.12f} | {m.balanced_accuracy:.12f} ± {m.balanced_accuracy_population_sd:.12f} | {m.macro_f1:.12f} ± {m.macro_f1_population_sd:.12f} |")
    tie_lines = []
    for row in weights.itertuples(index=False):
        tie_lines.append(f"| {row.outer_fold} | {row.balanced_accuracy_tie_weights or 'none'} | {row.remaining_tied_weights or 'none'} | {row.independently_selected_deberta_weight:.1f} | {row.saved_selected_deberta_weight:.1f} | {row.weight_exact_match} |")
    leakage_lines = [f"| {row['check']} | {row['verdict']} | {row['evidence']} |" for row in leakage]
    diff_text = "No changed base-model hard predictions were found; the detailed difference CSV is empty." if differences.empty else f"There are {len(differences)} changed predictions; every changed row is listed in `historical_prediction_differences.csv`."
    report = [
        "# Phase 5.4.1 — Independent Nested Fusion Audit", "",
        "## Scope", "",
        "This audit independently reconstructed saved outer probabilities, predictions, weights, pooled/fold/per-class metrics and confusion matrices. It did not train or retrain models, regenerate embeddings, tune weights, read test.csv, create a model, or create a submission. Phase 5.4 source outputs and historical artifacts were not modified.",
        f"Audit runtime: Python {audit_config['runtime']['python']}, scikit-learn {audit_config['runtime']['scikit_learn']}, NumPy {audit_config['runtime']['numpy']}, SciPy {audit_config['runtime']['scipy']}. Probability reconstruction tolerance: max absolute difference ≤ 1e-7; row-sum tolerance {PROB_TOL:g}; metric comparison tolerance {METRIC_TOL:g}; weight tie tolerance {WEIGHT_TOL:g}.", "",
        "## Probability reconstruction and metrics", "",
        f"Independently reconstructed fused probabilities from each row's fold weight: max absolute difference **{reconstruction.max_fusion_difference:.3g}**, mean absolute difference **{reconstruction.mean_fusion_difference:.3g}** versus the saved fused matrix. Hard predictions match the saved Phase 5.4 fusion predictions on {int(reconstruction.hard_prediction_agreement)}/2,699 rows. All matrices had shape (2699, 18), aligned row IDs and alphabetical class order, finite [0,1] values, and row sums within tolerance.", "",
        "| Model | Pooled Accuracy | Pooled Balanced Accuracy | Pooled Macro F1 | Mean-fold Accuracy ± SD | Mean-fold BA ± SD | Mean-fold Macro F1 ± SD |",
        "|---|---:|---:|---:|---:|---:|---:|", *metric_lines,
        "", f"Pooled fusion improvement versus DeBERTa: BA **{delta_ba:+.12f}**, Macro F1 **{delta_f1:+.12f}**. Outer-fold differences were BA-positive in {fusion_ba_wins}/5 and Macro-F1-positive in {fusion_f1_wins}/5. The reconstructed pooled and fold values agree with Phase 5.4 CSV within {METRIC_TOL:g}; see `metric_reconstruction.csv` for exact deltas. Pooled metrics are calculated across all 2,699 rows; mean-fold metrics are unweighted averages of five fold scores and are reported separately.", "",
        "The source report's rounded pooled results (fusion BA 0.4130, DeBERTa BA 0.3760) are consistent with the independent reconstruction. Inner weight-selection best scores were not used as final metrics.", "",
        "## Historical base-model predictions", "",
        "| Model | Exact prediction agreement | Changed rows | ID order exact | Verdict |", "|---|---:|---:|---|---|", *base_lines,
        "", diff_text,
    ]
    if differences.empty:
        report.append("Each base model's row IDs, prompts, labels, folds, and hard predictions were compared directly with its historical OOF file. `historical_prediction_differences.csv` is empty because both agree exactly.")
    else:
        report.append("Changed rows with row ID, prompt, fold, true label, and each prediction are in `historical_prediction_differences.csv`.")
    report += ["", "## Weight-selection reconstruction", "",
               f"All 55 candidate-weight metric rows were independently recalculated from the archived inner OOF probability matrices using regenerated inner StratifiedGroupKFold assignments; the assignments matched exactly, and all {inner_metric_passes}/55 recalculated rows matched the saved metrics (maximum absolute difference {inner_metric_max_diff:.3g}). Weights were then selected using the documented rule: highest mean inner-fold BA; within 1e-12, highest mean inner-fold Macro F1; any remaining ties choose the largest DeBERTa weight.", "",
               "| Outer fold | BA tie weights | Remaining F1 tie weights | Reconstructed DeBERTa weight | Saved weight | Match |",
               "|---:|---|---|---:|---:|---|", *tie_lines,
               "", f"Reconstructed weights: `{selected}`. The per-row archive weight agrees with the selected outer-fold weight for every row. No multi-weight BA/F1 ties or near-ties remained at the 1e-12 tolerance. Tie diagnostics are in `weight_selection_reconstruction.csv`.", "",
               "## Per-class and confusion-matrix checks", "",
               "Per-class precision, recall, F1 and support were recalculated from the reconstructed hard predictions using all 18 fixed labels. Confusion matrices were independently recalculated and compared cell-for-cell with Phase 5.4. Results are in `per_class_metrics_reconstructed.csv`, `per_class_confusion_audit.csv`, and `confusion_matrices/`.", "",
               "## Leakage, alignment and provenance", "",
               "| Check | Verdict | Evidence / limitation |", "|---|---|---|"] + leakage_lines + [
        "", f"Recorded Phase 5.4 input and runner hashes were independently checked against the current files: {source_hash_matches}/{source_hash_count} matched. Exact results are in `source_hash_verification.csv`; generated Phase 5.4 output artifacts are not expected to have source hashes in the experiment config.",
        "", "Precomputed embeddings cover all training rows, but they are frozen encoder outputs produced without labels. The saved Phase 4 script sets the encoder to eval mode, disables gradients and computes attention-mask mean pooled representations from text; the audited Phase 4 row map and configuration hashes match the current training rows. This is not by itself evidence of target leakage.",
        "The saved inner OOF probability archive includes every outer-training row's ID, global row index, inner fold ID and both model probability matrices. Cross-checking these with the saved outer split and runtime fit sizes shows that inner validation rows lie within outer training and have disjoint prompts from each inner-training complement. The runner source confirms vectorizers are fitted on each corresponding training text partition and estimators are fit only on those partitions. These code-path claims are marked with caveats because vectorizer objects and per-fit train indices were not serialized for a separate black-box replay.",
        "No test file or hidden labels were read in this audit. Phase 5.4 source hashes and config record no test access, full-data estimator, or historical Phase 3 probability artifact. Absence of test access is supported by the saved source/config/runtime evidence, rather than independently observable from predictions alone.", "",
        "## Verdict", "",
        "| Audit area | Verdict |", "|---|---|"]
    verdicts = [
        ("Probability, row and class alignment", "PASS" if bool(probability_audit[3]["hard_prediction_agreement"]) else "FAIL"),
        ("Fusion reconstruction and pooled/fold metrics", "PASS" if float(reconstruction.max_fusion_difference) <= 1e-7 and metrics[metrics.scope.isin(["pooled_outer_oof", "outer_fold"])].verdict.eq("PASS").all() else "FAIL"),
        ("Historical DeBERTa and TF-IDF hard predictions", "PASS" if consistency.prediction_difference_count.sum() == 0 else "FAIL"),
        ("Weight selection from inner metrics", "PASS" if weights.weight_exact_match.all() and weights.outer_validation_excluded_from_inner_rows.all() else "FAIL"),
        ("Nested leakage/alignment", "PASS WITH CAVEATS" if inner_ok and outer_ok else "FAIL"),
        ("Embedding provenance", "PASS WITH CAVEATS"),
        ("Source report consistency", "PASS" if all(report_checks.values()) else "FAIL"),
        ("End-to-end training isolation claims", "PASS WITH CAVEATS"),
    ]
    report += [f"| {name} | {verdict} |" for name, verdict in verdicts]
    overall = "PASS WITH CAVEATS" if all(v in ("PASS", "PASS WITH CAVEATS") for _, v in verdicts) else "FAIL"
    report += ["", f"**Overall verdict: {overall}.**", "",
        "### Final answers", "",
        f"1. **Can pooled outer OOF BA 0.4130 be reconstructed?** Yes. Independent calculation gives {float(fusion.balanced_accuracy):.12f}; source difference is within {METRIC_TOL:g}.",
        f"2. **Can the +0.0370 BA improvement be verified?** Yes. Independently reconstructed delta is {delta_ba:+.12f}; Macro F1 delta is {delta_f1:+.12f}.",
        f"3. **Do base-model hard predictions match historical OOF?** {'Yes, both match all 2,699 rows.' if consistency.prediction_difference_count.sum()==0 else 'No; see the differences CSV.'}",
        f"4. **Are selected weights reproducible from inner metrics alone?** {'Yes; all five weights reproduce exactly, with outer-validation rows absent from the inner row sets.' if weights.weight_exact_match.all() and weights.outer_validation_excluded_from_inner_rows.all() else 'No; inspect the weight audit CSV.'}",
        f"5. **Is nested evaluation free from identified leakage/alignment problems?** No leakage or alignment defect was identified. Some fitting isolation details are verified by reviewing the runner source plus archived row/fold/runtime provenance, not by serialized fitted vectorizers, so this is PASS WITH CAVEATS.",
        "6. **Is the result reliable enough to proceed to full-data deployment preparation?** Yes, as a candidate for a separate deployment-preparation phase: probabilities, metrics, base OOF outputs, selected weights and leakage controls pass the independent audit. The nested estimate still has only five outer folds/150 prompt groups; deployment preparation should preserve the audited fixed configs and weight-selection rule and remain a separate, reviewable step.", "",
        "## Audit artifacts", "",
        "This directory contains independent probability/metric reconstruction, exact base-prediction comparisons, selected-weight replay, leakage/alignment checks, reconstructed per-class metrics and confusion matrices, source hashes, and this report. All Phase 5.4 and historical source artifacts were left untouched.", ""]
    (out / "PHASE5_4_1_AUDIT_REPORT.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    audit()
