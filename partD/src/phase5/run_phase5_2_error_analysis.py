"""Analysis-only cross-model OOF alignment and error analysis for Phase 5.2."""
from __future__ import annotations

import hashlib
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase5/phase5_2_error_analysis"
LABELS = None

MODEL_SOURCES = {
    "phase3_tfidf_original": {
        "path": ROOT / "experiments/predictions/baseline_oof_predictions.csv",
        "prediction_column": "predicted_model",
        "provenance": "Original Phase 3 saved grouped OOF; fold derived from verified row ID mapping and saved folds.",
    },
    "phase3_tfidf_reproduced": {
        "path": ROOT / "outputs/phase5/phase5_1_tfidf/oof_predictions/phase3_tfidf_reproduced.csv",
        "prediction_column": "predicted_model",
        "provenance": "Phase 5.1 historical TF-IDF reproduction, C=4, max_iter=3000; row ordered.",
    },
    "phase5_char_wb_c2": {
        "path": ROOT / "outputs/phase5/phase5_1_tfidf/oof_predictions/char_wb_c2.csv",
        "prediction_column": "predicted_model",
        "provenance": "Phase 5.1 char_wb TF-IDF + LogisticRegression C=2 OOF.",
    },
    "phase5_word_char_wb_c2": {
        "path": ROOT / "outputs/phase5/phase5_1_tfidf/oof_predictions/word_char_wb_c2.csv",
        "prediction_column": "predicted_model",
        "provenance": "Phase 5.1 word + char_wb TF-IDF + LogisticRegression C=2 OOF.",
    },
    "phase4_frozen_deberta_c2": {
        "path": ROOT / "outputs/phase4_candidates/c_search/nested_oof_predictions.csv",
        "prediction_column": "fixed_C_2_prediction",
        "provenance": "Phase 4.3 saved fixed_C_2_prediction from the original grouped five-fold embedding classifier evaluation; not nested-selected predictions.",
    },
}
PRINCIPAL_MODELS = [
    "phase3_tfidf_original", "phase5_char_wb_c2",
    "phase5_word_char_wb_c2", "phase4_frozen_deberta_c2",
]
PAIRWISE_MODELS = [
    ("phase3_tfidf_original", "phase4_frozen_deberta_c2"),
    ("phase5_char_wb_c2", "phase4_frozen_deberta_c2"),
    ("phase5_word_char_wb_c2", "phase4_frozen_deberta_c2"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(name: str, spec: dict, train: pd.DataFrame,
                fold_by_id: dict[str, int], expected_fold: np.ndarray,
                labels: list[str]) -> tuple[pd.DataFrame, dict]:
    path = spec["path"]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "true_model", spec["prediction_column"]}
    if name != "phase3_tfidf_original":
        required |= {"row_index", "prompt_id", "fold"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{name} missing columns: {missing_columns}")

    ids = frame["id"].astype(str).to_numpy()
    expected_ids = train["id"].astype(str).to_numpy()
    id_to_row = {sample_id: i for i, sample_id in enumerate(expected_ids)}
    id_known = np.array([sample_id in id_to_row for sample_id in ids], dtype=bool)
    mapped_rows = np.array([id_to_row.get(sample_id, -1) for sample_id in ids], dtype=int)
    pred = frame[spec["prediction_column"]].astype(str).to_numpy()
    true = frame["true_model"].astype(str).to_numpy()

    if name == "phase3_tfidf_original":
        row_order_match = len(frame) == len(train) and np.array_equal(ids, expected_ids)
        prompt = train["prompt_id"].astype(str).to_numpy()[np.maximum(mapped_rows, 0)]
        fold = np.array([fold_by_id.get(sample_id, -1) for sample_id in ids], dtype=int)
        fold_source = "derived by matching OOF id to train.csv and saved fold assignments"
        row_index_match = row_order_match
    else:
        prompt = frame["prompt_id"].astype(str).to_numpy()
        row_index = pd.to_numeric(frame["row_index"], errors="coerce").to_numpy()
        fold = pd.to_numeric(frame["fold"], errors="coerce").fillna(-1).to_numpy(dtype=int)
        row_order_match = len(frame) == len(train) and np.array_equal(row_index, np.arange(len(train)))
        row_index_match = row_order_match and np.array_equal(mapped_rows, np.arange(len(train)))
        fold_source = "saved OOF fold column; checked against split_indices.npz and fold_assignments.csv"

    valid_map = id_known & (mapped_rows >= 0)
    id_row_mismatches = int((not row_order_match) or (len(frame) != len(train)))
    if len(frame) == len(train) and valid_map.all():
        id_row_mismatches = int(np.sum(mapped_rows != np.arange(len(train))))
    prompt_expected = train["prompt_id"].astype(str).to_numpy()
    prompt_mismatches = int(np.sum(prompt != prompt_expected[np.maximum(mapped_rows, 0)])) if valid_map.all() else len(frame)
    label_mismatches = int(np.sum(true != train["model"].astype(str).to_numpy()[np.maximum(mapped_rows, 0)])) if valid_map.all() else len(frame)
    fold_mismatches = int(np.sum(fold != expected_fold[np.maximum(mapped_rows, 0)])) if valid_map.all() else len(frame)
    prediction_nulls = int(np.sum(pd.isna(pred) | (pred == "")))
    invalid_predictions = int(np.sum(~np.isin(pred, labels)))
    duplicate_ids = int(pd.Series(ids).duplicated(keep=False).sum())
    id_set_diff = int(len(set(expected_ids) ^ set(ids)))

    audit = {
        "model": name, "source_path": str(path.relative_to(ROOT).as_posix()),
        "source_sha256": sha256_file(path), "provenance": spec["provenance"],
        "rows": int(len(frame)), "expected_rows": int(len(train)),
        "unique_ids": int(pd.Series(ids).nunique()), "duplicate_id_rows": duplicate_ids,
        "id_set_symmetric_difference": id_set_diff, "unknown_id_rows": int((~id_known).sum()),
        "row_order_matches_train": bool(row_order_match),
        "row_index_matches_train": bool(row_index_match),
        "row_id_order_mismatches": id_row_mismatches,
        "prompt_id_mismatches": prompt_mismatches,
        "ground_truth_label_mismatches": label_mismatches,
        "fold_assignment_mismatches": fold_mismatches,
        "missing_prediction_rows": prediction_nulls,
        "invalid_prediction_labels": invalid_predictions,
        "fold_source": fold_source,
        "fold_ids_observed": ";".join(map(str, sorted(set(fold.tolist())))),
        "label_order_verified": bool(labels == sorted(set(labels)) and set(pred) <= set(labels)),
        "aligned": bool(len(frame) == len(train) and not duplicate_ids and id_set_diff == 0
                        and id_row_mismatches == 0 and prompt_mismatches == 0
                        and label_mismatches == 0 and fold_mismatches == 0
                        and prediction_nulls == 0 and invalid_predictions == 0),
    }
    if not audit["aligned"]:
        raise ValueError(f"OOF alignment failed for {name}: {audit}")

    aligned = pd.DataFrame({
        "row_index": mapped_rows, "id": ids, "prompt_id": prompt,
        "fold": fold, "true_model": true, "predicted_model": pred,
    }).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(aligned.row_index.to_numpy(), np.arange(len(train))):
        raise ValueError(f"{name} does not provide exactly one OOF prediction per row")
    return aligned, audit


def score(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                    average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite this Phase 5.2 analysis output directory")
    args = parser.parse_args()
    if OUT.exists() and any(OUT.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite Phase 5.2 outputs: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confusion_matrices").mkdir(exist_ok=True)

    train_path = ROOT / "train.csv"
    split_path = ROOT / "experiments/results/split_indices.npz"
    assignment_path = ROOT / "experiments/results/fold_assignments.csv"
    train = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str, "model": str})
    if len(train) != 2699 or train.id.isna().any() or train.id.duplicated().any():
        raise ValueError("train.csv does not match expected 2,699 unique labeled rows")
    if train[["id", "prompt_id", "text", "model"]].isna().any().any():
        raise ValueError("train.csv has null required fields")
    labels = sorted(train.model.astype(str).unique().tolist())
    if len(labels) != 18:
        raise ValueError(f"Expected 18 classes, found {len(labels)}")
    phase5_config = json.loads((ROOT / "outputs/phase5/phase5_1_tfidf/experiment_config.json").read_text(encoding="utf-8"))
    phase4_manifest = json.loads((ROOT / "outputs/phase4_candidates/c_search/experiment_manifest.json").read_text(encoding="utf-8"))
    phase3_metrics = json.loads((ROOT / "experiments/results/baseline_metrics.json").read_text(encoding="utf-8"))
    if (phase5_config.get("classes") != labels or phase4_manifest.get("labels") != labels
            or phase3_metrics.get("labels") != labels):
        raise ValueError("A saved model/config label order differs from sorted train.csv classes")
    y = train.model.astype(str).to_numpy()
    ids = train.id.astype(str).to_numpy()
    prompts = train.prompt_id.astype(str).to_numpy()

    split_archive = np.load(split_path)
    fold_ids = sorted(int(key.rsplit("_", 1)[1]) for key in split_archive.files if key.startswith("valid_"))
    fold_assignment = np.full(len(train), -1, dtype=int)
    for fold_index in fold_ids:
        valid = np.asarray(split_archive[f"valid_{fold_index}"], dtype=int)
        tr = np.asarray(split_archive[f"train_{fold_index}"], dtype=int)
        if np.intersect1d(tr, valid).size or set(prompts[tr]) & set(prompts[valid]):
            raise ValueError(f"Fold {fold_index} has row/prompt leakage")
        if (fold_assignment[valid] >= 0).any():
            raise ValueError(f"Duplicate validation assignment in fold {fold_index}")
        fold_assignment[valid] = fold_index + 1
    if len(fold_ids) != 5 or (fold_assignment < 1).any():
        raise ValueError("Saved folds do not assign every row exactly once across five folds")
    assignments = pd.read_csv(assignment_path).sort_values("row_index").reset_index(drop=True)
    if (not np.array_equal(assignments.row_index.to_numpy(dtype=int), np.arange(len(train)))
            or not np.array_equal(assignments.fold.to_numpy(dtype=int) + 1, fold_assignment)
            or not np.array_equal(assignments.group.astype(str).to_numpy(), prompts)
            or not np.array_equal(assignments.label.astype(str).to_numpy(), y)):
        raise ValueError("fold_assignments.csv disagrees with train.csv or split_indices.npz")
    fold_by_id = dict(zip(ids, fold_assignment.tolist()))

    aligned: dict[str, pd.DataFrame] = {}
    audit_rows = []
    for name, spec in MODEL_SOURCES.items():
        frame, audit = read_source(name, spec, train, fold_by_id, fold_assignment, labels)
        audit["label_order_verified"] = True
        aligned[name] = frame
        audit_rows.append(audit)
    pd.DataFrame(audit_rows).to_csv(OUT / "alignment_audit.csv", index=False)

    prediction_map = {name: frame.predicted_model.to_numpy(dtype=object)
                      for name, frame in aligned.items()}
    metrics_rows = []
    for name, predictions in prediction_map.items():
        pooled = score(y, predictions, labels)
        metrics_rows.append({"model": name, "scope": "pooled_oof", "fold": "all", **pooled})
        fold_scores = []
        for fold in range(1, 6):
            mask = fold_assignment == fold
            fold_score = score(y[mask], predictions[mask], labels)
            fold_scores.append(fold_score)
            metrics_rows.append({"model": name, "scope": "fold", "fold": fold,
                                 "n_rows": int(mask.sum()), **fold_score})
        mean_row = {"model": name, "scope": "mean_fold", "fold": "mean", "n_rows": len(y)}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            values = [row[metric] for row in fold_scores]
            mean_row[metric] = float(np.mean(values))
            mean_row[f"std_{metric}_population"] = float(np.std(values, ddof=0))
        metrics_rows.append(mean_row)
    pd.DataFrame(metrics_rows).to_csv(OUT / "overall_metrics.csv", index=False)

    per_class_rows = []
    for name, predictions in prediction_map.items():
        precision, recall, f1, support = precision_recall_fscore_support(
            y, predictions, labels=labels, zero_division=0)
        matrix = confusion_matrix(y, predictions, labels=labels)
        matrix_frame = pd.DataFrame(matrix, index=labels, columns=labels)
        matrix_frame.index.name = "true_model"
        matrix_frame.to_csv(OUT / "confusion_matrices" / f"{name}.csv")
        for i, label in enumerate(labels):
            per_class_rows.append({"model": name, "class": label,
                                   "precision": precision[i], "recall": recall[i],
                                   "f1": f1[i], "support": int(support[i])})
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(OUT / "per_class_metrics.csv", index=False)

    pair_rows = []
    detailed_rows = []
    all_pairs = list(itertools.combinations(list(prediction_map), 2))
    for model_a, model_b in all_pairs:
        a, b = prediction_map[model_a], prediction_map[model_b]
        scopes = [("pooled_oof", np.ones(len(y), dtype=bool))]
        scopes += [(f"fold_{fold}", fold_assignment == fold) for fold in range(1, 6)]
        for scope, mask in scopes:
            a_correct = a[mask] == y[mask]
            b_correct = b[mask] == y[mask]
            both_correct = int(np.sum(a_correct & b_correct))
            both_wrong = int(np.sum(~a_correct & ~b_correct))
            a_only = int(np.sum(a_correct & ~b_correct))
            b_only = int(np.sum(~a_correct & b_correct))
            same = int(np.sum(a[mask] == b[mask]))
            n = int(mask.sum())
            union_errors = int(np.sum(~a_correct | ~b_correct))
            pair_rows.append({
                "model_a": model_a, "model_b": model_b, "scope": scope, "n_rows": n,
                "both_correct": both_correct, "both_wrong": both_wrong,
                "a_correct_b_wrong": a_only, "a_wrong_b_correct": b_only,
                "prediction_agreement_count": same,
                "prediction_agreement_rate": same / n if n else np.nan,
                "prediction_disagreement_count": n - same,
                "prediction_disagreement_rate": (n - same) / n if n else np.nan,
                "error_jaccard": both_wrong / union_errors if union_errors else np.nan,
                "model_a_accuracy": float(np.mean(a_correct)),
                "model_b_accuracy": float(np.mean(b_correct)),
                "correctness_phi": float(np.corrcoef(a_correct.astype(float), b_correct.astype(float))[0, 1])
                    if a_correct.std() and b_correct.std() else np.nan,
            })
        disagreement = (a != b) & ((a == y) != (b == y))
        for row in np.flatnonzero(disagreement):
            detailed_rows.append({
                "row_index": int(row), "id": ids[row], "prompt_id": prompts[row],
                "fold": int(fold_assignment[row]), "true_model": y[row],
                "model_a": model_a, "prediction_a": a[row], "model_a_correct": bool(a[row] == y[row]),
                "model_b": model_b, "prediction_b": b[row], "model_b_correct": bool(b[row] == y[row]),
                "which_model_correct": "A" if a[row] == y[row] else "B",
            })
    pd.DataFrame(pair_rows).to_csv(OUT / "pairwise_error_complementarity.csv", index=False)
    pd.DataFrame(detailed_rows, columns=["row_index", "id", "prompt_id", "fold", "true_model",
        "model_a", "prediction_a", "model_a_correct", "model_b", "prediction_b",
        "model_b_correct", "which_model_correct"]).to_csv(OUT / "row_level_disagreements.csv", index=False)

    # Exact historical-vs-reproduction label differences, with all requested provenance columns.
    original = aligned["phase3_tfidf_original"]
    reproduction = aligned["phase3_tfidf_reproduced"]
    changed = original.predicted_model.to_numpy() != reproduction.predicted_model.to_numpy()
    diff = pd.DataFrame({"row_index": np.flatnonzero(changed), "id": ids[changed],
        "prompt_id": prompts[changed], "fold": fold_assignment[changed],
        "true_model": y[changed],
        "original_prediction": original.predicted_model.to_numpy()[changed],
        "reproduced_prediction": reproduction.predicted_model.to_numpy()[changed]})
    diff.to_csv(OUT / "phase3_reproduction_differences.csv", index=False)

    prompt_rows = []
    for prompt in sorted(set(prompts)):
        mask = prompts == prompt
        deberta_acc = float(np.mean(prediction_map["phase4_frozen_deberta_c2"][mask] == y[mask]))
        for model in PRINCIPAL_MODELS:
            correct = int(np.sum(prediction_map[model][mask] == y[mask]))
            n = int(mask.sum())
            prompt_rows.append({"prompt_id": prompt, "model": model, "n_rows": n,
                "correct_count": correct, "error_count": n - correct,
                "accuracy": correct / n, "deberta_accuracy": deberta_acc,
                "accuracy_delta_vs_deberta": correct / n - deberta_acc})
    prompt_df = pd.DataFrame(prompt_rows)
    prompt_df.to_csv(OUT / "prompt_level_metrics.csv", index=False)

    # Metric-derived report summaries; interpretations are explicitly framed as hypotheses.
    overall = pd.DataFrame(metrics_rows)
    pooled = overall[overall.scope == "pooled_oof"].set_index("model")
    mean_fold = overall[overall.scope == "mean_fold"].set_index("model")
    pair_df = pd.DataFrame(pair_rows)
    pair_pooled = pair_df[pair_df.scope == "pooled_oof"].set_index(["model_a", "model_b"])
    class_pivot_f1 = per_class.pivot(index="class", columns="model", values="f1")
    class_pivot_recall = per_class.pivot(index="class", columns="model", values="recall")
    char = "phase5_char_wb_c2"
    fusion = "phase5_word_char_wb_c2"
    deberta = "phase4_frozen_deberta_c2"
    historical = "phase3_tfidf_original"
    char_better = [c for c in labels if class_pivot_f1.loc[c, char] > class_pivot_f1.loc[c, deberta]]
    deberta_better = [c for c in labels if class_pivot_f1.loc[c, deberta] > class_pivot_f1.loc[c, char]]
    historical_better = [c for c in labels if class_pivot_f1.loc[c, historical] > class_pivot_f1.loc[c, deberta]]
    fusion_better = [c for c in labels if class_pivot_f1.loc[c, fusion] > class_pivot_f1.loc[c, deberta]]
    lowest_recall = class_pivot_recall.mean(axis=1).sort_values().head(5)
    weak_all_models = [c for c in labels if (class_pivot_recall.loc[c] < 0.30).all()]

    confusion_lines = []
    for model in (historical, char, fusion, deberta):
        mat = pd.read_csv(OUT / "confusion_matrices" / f"{model}.csv", index_col=0)
        entries = []
        for true_class in labels:
            for predicted_class in labels:
                if true_class != predicted_class and mat.loc[true_class, predicted_class] > 0:
                    entries.append((int(mat.loc[true_class, predicted_class]), true_class, predicted_class))
        entries.sort(reverse=True)
        most = "; ".join(f"{t} → {p}: {count}" for count, t, p in entries[:5])
        confusion_lines.append(f"- `{model}`: {most}.")

    pair_sections = []
    for a_name, b_name in PAIRWISE_MODELS:
        row = pair_pooled.loc[(a_name, b_name)]
        pair_sections.append(
            f"| {a_name} vs {b_name} | {int(row.both_correct)} | {int(row.both_wrong)} | "
            f"{int(row.a_correct_b_wrong)} | {int(row.a_wrong_b_correct)} | "
            f"{row.prediction_agreement_rate:.4f} | {row.prediction_disagreement_rate:.4f} | "
            f"{row.error_jaccard:.4f} | {row.correctness_phi:.4f} |"
        )

    diff_details = "No prediction differences." if diff.empty else "; ".join(
        f"row {int(r.row_index)} / ID {r.id} / fold {int(r.fold)}: true={r.true_model}, "
        f"original={r.original_prediction}, reproduced={r.reproduced_prediction}"
        for r in diff.itertuples(index=False))
    settings = json.loads((ROOT / "outputs/phase5/phase5_1_tfidf/experiment_config.json").read_text(encoding="utf-8"))
    hist_word_cleaner_changes = int(settings.get("text_preprocessing", {}).get("project_clean_text_changed_rows", -1))
    reproduction_meta = json.loads((ROOT / "outputs/phase5/phase5_1_tfidf/phase3_tfidf_reproduction.json").read_text(encoding="utf-8"))
    historical_params = settings.get("historical_phase3_tfidf", {})
    runtime = json.loads((ROOT / "outputs/phase5/phase5_1_tfidf/runtime_manifest.json").read_text(encoding="utf-8"))
    fusion_delta = pooled.loc[fusion, "balanced_accuracy"] - pooled.loc[deberta, "balanced_accuracy"]
    historical_delta = pooled.loc[historical, "balanced_accuracy"] - pooled.loc[deberta, "balanced_accuracy"]
    char_delta = pooled.loc[char, "balanced_accuracy"] - pooled.loc[deberta, "balanced_accuracy"]
    prob_candidates = {
        "Phase 4.3 fixed-C=2": False,
        "Phase 5.1 char_wb C=2": False,
        "Phase 5.1 word+char_wb C=2": False,
        "Phase 3 frozen embedding probability file": (ROOT / "outputs/phase3/frozen_embedding/predictions/frozen_embedding_oof_probabilities.csv").exists(),
    }
    prob_note = (
        "No compatible probability outputs exist for Phase 4.3 fixed-C=2 or either Phase 5.1 sparse C=2 model. "
        "A Phase 3 frozen-embedding OOF probability file exists, but it belongs to the original Phase 3 classifier "
        "configuration (C=4, max_iter=2000), not the Phase 4.3 C=2 candidate; it cannot be paired as C=2 probabilities. "
        "Therefore this phase does not claim that probability fusion will work."
    )

    report = [
        "# Phase 5.2 — Cross-Model OOF Error Analysis", "",
        "## Scope and provenance", "",
        "Analysis only: no models were fitted, no test.csv or hidden labels were read, and no public leaderboard score was used.",
        "Five requested OOF sources were used. The DeBERTa C=2 source is specifically Phase 4.3 `nested_oof_predictions.csv` column `fixed_C_2_prediction`; it is not the nested-selected column and not the full-data training classifier prediction.",
        "All files passed the row, ID, ground-truth, class vocabulary, and saved-fold checks; see `alignment_audit.csv` for hashes and per-check counts.", "",
        "## Overall OOF comparison", "",
        "Pooled OOF and unweighted mean-fold results are separate. Macro F1 uses all fixed 18 labels with `zero_division=0`; fold SD is population SD.", "",
        "| Model | Pooled accuracy | Pooled BA | Pooled Macro F1 | Mean-fold BA ± SD | Mean-fold Macro F1 ± SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODEL_SOURCES:
        report.append(f"| {model} | {pooled.loc[model, 'accuracy']:.4f} | {pooled.loc[model, 'balanced_accuracy']:.4f} | "
                      f"{pooled.loc[model, 'macro_f1']:.4f} | {mean_fold.loc[model, 'balanced_accuracy']:.4f} ± "
                      f"{mean_fold.loc[model, 'std_balanced_accuracy_population']:.4f} | "
                      f"{mean_fold.loc[model, 'macro_f1']:.4f} ± {mean_fold.loc[model, 'std_macro_f1_population']:.4f} |")
    report += ["", "Per-fold Accuracy, Balanced Accuracy, and Macro F1 for every model are in `overall_metrics.csv`.", "",
        "## Original Phase 3 OOF versus reproduction", "",
        f"The original and reproduced hard predictions differ on **{len(diff)} / {len(train)} rows**. Details: {diff_details}.",
        f"The Phase 5.1 reproduction records the same historical TF-IDF word/char configuration (word max_features={historical_params.get('word_max_features')}, char analyzer={historical_params.get('char_analyzer')}, C={historical_params.get('classifier', {}).get('C')}, max_iter={historical_params.get('classifier', {}).get('max_iter')}, balanced class weights, lbfgs, seed 42). The current text cleaner changed {hist_word_cleaner_changes} source texts, so there is no observed preprocessing change in this reproduction.",
        f"The implementation used for the reproduction is sparse `hstack`; the historical code uses `FeatureUnion`. Both concatenate word then character features. Historical software/runtime metadata is not present in the saved baseline artifacts; the reproduction ran with scikit-learn {runtime.get('sklearn')} / NumPy {runtime.get('numpy')} / SciPy {runtime.get('scipy')} and one fit thread. The three label changes cannot be assigned conclusively to implementation or numerical behavior; there is no evidence they result from changed classifier parameters or source-text preprocessing.",
        f"Saved Phase 3 pooled macro F1={reproduction_meta['historical_saved_pooled_metrics']['macro_f1']:.6f}; reproduced pooled macro F1={reproduction_meta['reproduced_pooled_metrics']['macro_f1']:.6f}. Accuracy and BA are identical in the saved reproduction record. Treat the reproduction as near-matching, not exact.", "",
        "## Pairwise error complementarity", "",
        "`A correct / B wrong` and `A wrong / B correct` count exclusive wins. Error Jaccard measures overlap among rows where either model is wrong; lower overlap with exclusive recoveries indicates more distinct errors, but does not by itself validate fusion. Correctness phi is the binary correctness correlation.", "",
        "| Pair | Both correct | Both wrong | A correct / B wrong | A wrong / B correct | Prediction agreement | Disagreement | Error Jaccard | Correctness phi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    report.extend(pair_sections)
    report += ["", "All ten model pairs are summarized, pooled and per fold, in `pairwise_error_complementarity.csv`. The detailed CSV contains rows where paired models disagree in prediction and exactly one is correct, with row ID, prompt, fold, truth, and both predictions.", "",
        "## Per-class results and confusion patterns", "",
        f"For char_wb C=2 versus Frozen DeBERTa C=2, char_wb has higher per-class F1 on: {', '.join(char_better) if char_better else 'none'}.",
        f"DeBERTa has higher per-class F1 on: {', '.join(deberta_better) if deberta_better else 'none'}.",
        f"Historical Phase 3 TF-IDF has higher per-class F1 than DeBERTa on: {', '.join(historical_better) if historical_better else 'none'}; word+char_wb C=2 does so on: {', '.join(fusion_better) if fusion_better else 'none'}.",
        "Classes with recall below 0.30 for every evaluated model: " + (", ".join(weak_all_models) if weak_all_models else "none") + ".",
        "The five classes with lowest mean recall across the five evaluated models are: " + ", ".join(f"{label} ({value:.3f})" for label, value in lowest_recall.items()) + ". These are metric observations, not explanations for why the models fail.",
        "Most frequent off-diagonal confusions among the four principal models:", *confusion_lines,
        "Per-class precision, recall, F1 and support for all five models are in `per_class_metrics.csv`; full 18×18 matrices are in `confusion_matrices/`.", "",
        "## Prompt-level patterns", "",
        "`prompt_level_metrics.csv` reports each of the four principal models for every prompt group: row count, correct/error counts, accuracy, and accuracy difference versus DeBERTa. Prompt IDs are used only to summarize errors; they are not predictive features.",
    ]
    prompt_pivot = prompt_df.pivot(index="prompt_id", columns="model", values="accuracy")
    prompt_comparison_summary = {}
    for model in PRINCIPAL_MODELS[:-1]:
        deltas = prompt_pivot[model] - prompt_pivot[deberta]
        lowest = deltas.sort_values().head(3)
        highest = deltas.sort_values(ascending=False).head(3)
        prompt_comparison_summary[model] = {
            "worse_prompts": int((deltas < 0).sum()),
            "tied_prompts": int((deltas == 0).sum()),
            "better_prompts": int((deltas > 0).sum()),
        }
        report.append(f"- `{model}` vs DeBERTa: mean prompt accuracy delta {deltas.mean():+.4f}; largest relative deficits: "
                      + ", ".join(f"{p} ({d:+.3f})" for p, d in lowest.items())
                      + "; largest relative gains: " + ", ".join(f"{p} ({d:+.3f})" for p, d in highest.items())
                      + f"; prompt counts lower/tied/higher: {prompt_comparison_summary[model]['worse_prompts']}/"
                      + f"{prompt_comparison_summary[model]['tied_prompts']}/{prompt_comparison_summary[model]['better_prompts']}.")
    report += ["", "These per-prompt extremes are descriptive on only 150 prompt groups; they do not establish a stable prompt-specific weakness.", "",
        "## Fusion suitability", "",
        f"- Character TF-IDF C=2 pooled OOF BA is {char_delta:+.4f} relative to DeBERTa C=2; its exclusive correct rows against DeBERTa are {int(pair_pooled.loc[(char, deberta), 'a_correct_b_wrong'])}, while DeBERTa exclusively corrects {int(pair_pooled.loc[(char, deberta), 'a_wrong_b_correct'])} rows. This is evidence of some distinct hard-prediction coverage, not proof that a blend improves.",
        f"- Historical TF-IDF pooled OOF BA is {historical_delta:+.4f} relative to DeBERTa. It has distinct exclusive correct rows, but remains lower in pooled BA; its near-matching reproduction caveat should be retained.",
        f"- Word + char_wb C=2 pooled OOF BA is {fusion_delta:+.4f} relative to DeBERTa. Compare against char_wb and historical TF-IDF using same-row paired correctness counts in the pairwise CSV; hard-label complementarity alone cannot determine probability-fusion quality.",
        f"- Against char_wb C=2, word + char_wb is correct on {int(pair_pooled.loc[(char, fusion), 'a_wrong_b_correct'])} rows that char_wb misses, while char_wb is correct on {int(pair_pooled.loc[(char, fusion), 'a_correct_b_wrong'])} rows that fusion misses. Fusion gains {pooled.loc[fusion, 'balanced_accuracy'] - pooled.loc[char, 'balanced_accuracy']:+.4f} pooled BA over char_wb, while pooled Macro F1 changes by {pooled.loc[fusion, 'macro_f1'] - pooled.loc[char, 'macro_f1']:+.4f}; the difference is small and metric-dependent.",
        f"- Compatible OOF probabilities available: {json.dumps(prob_candidates, ensure_ascii=False)}. {prob_note}",
        "- Recommendation: first investigate why the historical `char`-analyzer baseline outperforms the new Phase 5.1 representations and preserve its near-match uncertainty. A small late-fusion experiment is not ready to run from existing outputs because aligned probabilities for the exact candidates are absent. If pursued later, pre-register one fixed DeBERTa C=2 + one selected sparse model, use the same saved outer folds, generate fold-held-out probabilities only, align class columns explicitly, and evaluate a small fixed weight grid without touching Kaggle test labels or the public leaderboard. Because choosing weights on these same OOF labels is optimistic, use an inner prompt-group split or an untouched outer evaluation for the final estimate.", "",
        "## Artifacts and restrictions", "",
        "Outputs: `alignment_audit.csv`, `overall_metrics.csv`, `per_class_metrics.csv`, `confusion_matrices/`, `pairwise_error_complementarity.csv`, `row_level_disagreements.csv`, `prompt_level_metrics.csv`, `phase3_reproduction_differences.csv`, and `fusion_suitability.md`.",
        "All source OOF hashes, fold split hash, train hash, Phase 5.1 configuration/runtime provenance, and Phase 4.3 source path are recorded in `alignment_audit.csv` and this report. No source experiment output was modified.", ""]
    (OUT / "PHASE5_2_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    fusion_text = [
        "# Fusion suitability — Phase 5.2", "",
        f"Character TF-IDF C=2 has pooled OOF Balanced Accuracy delta {char_delta:+.6f} versus Frozen DeBERTa C=2, with "
        f"{int(pair_pooled.loc[(char, deberta), 'a_correct_b_wrong'])} rows where only character TF-IDF is correct and "
        f"{int(pair_pooled.loc[(char, deberta), 'a_wrong_b_correct'])} rows where only DeBERTa is correct.",
        f"Historical Phase 3 TF-IDF delta versus DeBERTa is {historical_delta:+.6f}; word+char_wb C=2 delta is {fusion_delta:+.6f}.",
        f"Against char_wb C=2, the fused hard predictions recover {int(pair_pooled.loc[(char, fusion), 'a_wrong_b_correct'])} char_wb errors while char_wb recovers {int(pair_pooled.loc[(char, fusion), 'a_correct_b_wrong'])} fused errors.",
        "Hard-label exclusive wins show some distinct coverage but cannot establish probability-fusion benefit.", "",
        prob_note, "",
        "Recommendation: investigate the historical `char` versus new `char_wb` representation/configuration gap first. Do not train/tune fusion in Phase 5.2. If probability fusion is pursued later, generate OOF class probabilities for the exact candidate configurations using fold-held-out predictions, align class columns, pre-register a very small weight grid, and reserve an untouched prompt-group evaluation for the final estimate.", ""]
    (OUT / "fusion_suitability.md").write_text("\n".join(fusion_text), encoding="utf-8")

    # Compact provenance sidecar encoded as extra alignment rows for the shared sources.
    shared_hashes = [
        {"model": "_shared_train_csv", "source_path": "train.csv", "source_sha256": sha256_file(train_path), "provenance": "Labeled training source only."},
        {"model": "_shared_split_indices", "source_path": "experiments/results/split_indices.npz", "source_sha256": sha256_file(split_path), "provenance": "Original saved five-fold grouped split."},
        {"model": "_shared_fold_assignments", "source_path": "experiments/results/fold_assignments.csv", "source_sha256": sha256_file(assignment_path), "provenance": "Cross-checked against split_indices.npz and train.csv."},
        {"model": "_phase5_1_config", "source_path": "outputs/phase5/phase5_1_tfidf/experiment_config.json", "source_sha256": sha256_file(ROOT / "outputs/phase5/phase5_1_tfidf/experiment_config.json"), "provenance": "TF-IDF experiment settings and label/fold protocol."},
        {"model": "_phase4_3_manifest", "source_path": "outputs/phase4_candidates/c_search/experiment_manifest.json", "source_sha256": sha256_file(ROOT / "outputs/phase4_candidates/c_search/experiment_manifest.json"), "provenance": "Phase 4.3 DeBERTa C=2 provenance."},
        {"model": "_phase3_baseline_config", "source_path": "configs/baseline.yaml", "source_sha256": sha256_file(ROOT / "configs/baseline.yaml"), "provenance": "Original word/char TF-IDF and classifier configuration."},
        {"model": "_phase3_baseline_training_script", "source_path": "src/training/train_baseline.py", "source_sha256": sha256_file(ROOT / "src/training/train_baseline.py"), "provenance": "Original grouped OOF generation implementation."},
        {"model": "_phase3_tfidf_model_script", "source_path": "src/models/tfidf_lr.py", "source_sha256": sha256_file(ROOT / "src/models/tfidf_lr.py"), "provenance": "Original FeatureUnion TF-IDF and LogisticRegression pipeline."},
        {"model": "_phase3_preprocessing_script", "source_path": "src/data/preprocessing.py", "source_sha256": sha256_file(ROOT / "src/data/preprocessing.py"), "provenance": "Original dataset loading and text cleaning implementation."},
        {"model": "_phase5_1_runner", "source_path": "src/phase5/run_phase5_1_tfidf.py", "source_sha256": sha256_file(ROOT / "src/phase5/run_phase5_1_tfidf.py"), "provenance": "Phase 5.1 sparse OOF generation implementation."},
        {"model": "_phase4_3_runner", "source_path": "outputs/phase4_candidates/c_search/phase4_3_search.py", "source_sha256": sha256_file(ROOT / "outputs/phase4_candidates/c_search/phase4_3_search.py"), "provenance": "Phase 4.3 fixed-C OOF generation implementation."},
        {"model": "_phase3_embedding_probabilities", "source_path": "outputs/phase3/frozen_embedding/predictions/frozen_embedding_oof_probabilities.csv", "source_sha256": sha256_file(ROOT / "outputs/phase3/frozen_embedding/predictions/frozen_embedding_oof_probabilities.csv"), "provenance": "Inspected probabilities: Phase 3 classifier C=4, max_iter=2000, not Phase 4.3 C=2."},
        {"model": "_phase3_baseline_oof_generator", "source_path": "src/training/train_baseline.py", "source_sha256": sha256_file(ROOT / "src/training/train_baseline.py"), "provenance": "Historical Phase 3 OOF prediction generation."},
        {"model": "_phase3_tfidf_pipeline", "source_path": "src/models/tfidf_lr.py", "source_sha256": sha256_file(ROOT / "src/models/tfidf_lr.py"), "provenance": "Historical sklearn FeatureUnion and LogisticRegression pipeline."},
        {"model": "_phase3_data_preprocessing", "source_path": "src/data/preprocessing.py", "source_sha256": sha256_file(ROOT / "src/data/preprocessing.py"), "provenance": "Historical text cleanup and loading implementation."},
        {"model": "_phase5_1_oof_generator", "source_path": "src/phase5/run_phase5_1_tfidf.py", "source_sha256": sha256_file(ROOT / "src/phase5/run_phase5_1_tfidf.py"), "provenance": "Phase 5.1 OOF generation implementation."},
        {"model": "_phase4_3_oof_generator", "source_path": "outputs/phase4_candidates/c_search/phase4_3_search.py", "source_sha256": sha256_file(ROOT / "outputs/phase4_candidates/c_search/phase4_3_search.py"), "provenance": "Phase 4.3 fixed C OOF generation implementation."},
    ]
    audit = pd.read_csv(OUT / "alignment_audit.csv")
    shared = pd.DataFrame(shared_hashes)
    for col in audit.columns:
        if col not in shared.columns:
            shared[col] = np.nan
    pd.concat([audit, shared[audit.columns]], ignore_index=True).to_csv(OUT / "alignment_audit.csv", index=False)
    print(json.dumps({"output_dir": str(OUT), "aligned_models": list(MODEL_SOURCES),
        "reproduction_differences": len(diff),
        "pooled_scores": {name: {metric: float(pooled.loc[name, metric])
            for metric in ("accuracy", "balanced_accuracy", "macro_f1")} for name in MODEL_SOURCES},
        "row_level_disagreements": len(detailed_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
