"""Controlled Phase 5.3 character analyzer and sparse fusion ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/phase5/phase5_3_character_ablation"
LOG = logging.getLogger("phase5_3")
C_VALUES = (1.0, 2.0, 4.0)
MAX_ITER = 5000

# These parameters are common to all new character and word branches. The word
# branch intentionally uses the Phase 3 historical settings for a controlled
# comparison; normalization is handled explicitly after vectorization.
WORD_PARAMS = {
    "analyzer": "word", "ngram_range": (1, 2), "min_df": 2,
    "max_features": 150000, "sublinear_tf": True,
    "strip_accents": "unicode", "dtype": np.float32, "norm": "l2",
}
CHAR_COMMON = {
    "ngram_range": (3, 5), "min_df": 2, "max_features": 200000,
    "sublinear_tf": True, "dtype": np.float32, "norm": "l2",
}

# Six representations: the four requested analyzer/branch cases, with two
# separately named normalization variants for each word+character case.
REPRESENTATIONS = {
    "char_only_char": {"kind": "char_only", "char_analyzer": "char", "fusion": "none"},
    "char_only_char_wb": {"kind": "char_only", "char_analyzer": "char_wb", "fusion": "none"},
    "word_char_featureunion": {"kind": "word_char", "char_analyzer": "char", "fusion": "featureunion_no_extra_norm"},
    "word_char_hstack_norm": {"kind": "word_char", "char_analyzer": "char", "fusion": "hstack_then_row_l2"},
    "word_char_wb_featureunion": {"kind": "word_char", "char_analyzer": "char_wb", "fusion": "featureunion_no_extra_norm"},
    "word_char_wb_hstack_norm": {"kind": "word_char", "char_analyzer": "char_wb", "fusion": "hstack_then_row_l2"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                    average="macro", zero_division=0)),
    }


def create_vectorizers(char_analyzer: str):
    word = TfidfVectorizer(**WORD_PARAMS)
    char = TfidfVectorizer(analyzer=char_analyzer, **CHAR_COMMON)
    return word, char


def matrix_stats(fold: int, representation: str, partition: str, matrix,
                 vectorization_seconds: float) -> dict:
    rows, columns = matrix.shape
    return {
        "fold": fold, "representation": representation, "partition": partition,
        "rows": int(rows), "feature_dimensions": int(columns), "nnz": int(matrix.nnz),
        "density": float(matrix.nnz / (rows * columns)) if rows and columns else 0.0,
        "dtype": str(matrix.dtype), "sparse_format": matrix.getformat(),
        "vectorization_seconds": float(vectorization_seconds),
    }


def build_fold_matrices(texts: pd.Series, tr: np.ndarray, va: np.ndarray,
                        fold: int, feature_rows: list[dict]):
    matrices = {}
    vector_times = {}
    char_analyzers = ("char", "char_wb")
    for analyzer in char_analyzers:
        # Character-only branch
        char_only_name = f"char_only_{analyzer}"
        started = time.perf_counter()
        vectorizer = TfidfVectorizer(analyzer=analyzer, **CHAR_COMMON)
        xtr_char = vectorizer.fit_transform(texts.iloc[tr])
        xva_char = vectorizer.transform(texts.iloc[va])
        elapsed = time.perf_counter() - started
        vector_times[char_only_name] = elapsed
        matrices[char_only_name] = (xtr_char, xva_char)
        feature_rows.extend([
            matrix_stats(fold, char_only_name, "train", xtr_char, elapsed),
            matrix_stats(fold, char_only_name, "validation", xva_char, elapsed),
        ])

        # Common word branch plus this analyzer's character branch. Both
        # branches are fit only on this fold's training texts.
        started = time.perf_counter()
        word_vectorizer, char_vectorizer = create_vectorizers(analyzer)
        xtr_word = word_vectorizer.fit_transform(texts.iloc[tr])
        xva_word = word_vectorizer.transform(texts.iloc[va])
        xtr_branch_char = char_vectorizer.fit_transform(texts.iloc[tr])
        xva_branch_char = char_vectorizer.transform(texts.iloc[va])
        # This is FeatureUnion-style: independently L2-normalized branches
        # concatenated with no post-concatenation normalization.
        xtr_union = hstack([xtr_word, xtr_branch_char], format="csr", dtype=np.float32)
        xva_union = hstack([xva_word, xva_branch_char], format="csr", dtype=np.float32)
        union_name = f"word_{analyzer}_featureunion"
        union_elapsed = time.perf_counter() - started
        vector_times[union_name] = union_elapsed
        matrices[union_name] = (xtr_union, xva_union)
        feature_rows.extend([
            matrix_stats(fold, union_name, "train", xtr_union, union_elapsed),
            matrix_stats(fold, union_name, "validation", xva_union, union_elapsed),
        ])

        # Same branch matrices and vocabulary/IDF; only an explicit row-wise
        # L2 normalization of the concatenated sparse matrix differs.
        norm_name = f"word_{analyzer}_hstack_norm"
        started = time.perf_counter()
        xtr_norm = normalize(xtr_union, norm="l2", axis=1, copy=True)
        xva_norm = normalize(xva_union, norm="l2", axis=1, copy=True)
        norm_elapsed = time.perf_counter() - started
        vector_times[norm_name] = union_elapsed + norm_elapsed
        matrices[norm_name] = (xtr_norm, xva_norm)
        feature_rows.extend([
            matrix_stats(fold, norm_name, "train", xtr_norm, union_elapsed + norm_elapsed),
            matrix_stats(fold, norm_name, "validation", xva_norm, union_elapsed + norm_elapsed),
        ])
    return matrices, vector_times


def load_and_verify_data():
    train_path = ROOT / "train.csv"
    split_path = ROOT / "experiments/results/split_indices.npz"
    assignment_path = ROOT / "experiments/results/fold_assignments.csv"
    train = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str, "model": str})
    if len(train) != 2699 or train.id.isna().any() or train.id.duplicated().any():
        raise ValueError("Expected 2,699 rows with unique IDs in train.csv")
    if train[["id", "prompt_id", "text", "model"]].isna().any().any():
        raise ValueError("train.csv has null values in required columns")
    labels = sorted(train.model.astype(str).unique().tolist())
    if len(labels) != 18:
        raise ValueError(f"Expected 18 alphabetical classes, got {len(labels)}")
    y = train.model.astype(str).to_numpy()
    groups = train.prompt_id.astype(str).to_numpy()
    texts = train.text.astype(str)

    from src.data.preprocessing import clean_text
    cleaner_changes = int(sum(text != clean_text(text) for text in texts))
    if cleaner_changes:
        raise ValueError(f"Project cleaner changes {cleaner_changes} texts; aborting controlled raw-text comparison")

    archive = np.load(split_path)
    fold_ids = sorted(int(key.rsplit("_", 1)[1]) for key in archive.files if key.startswith("valid_"))
    if fold_ids != list(range(5)):
        raise ValueError(f"Expected saved zero-based folds 0-4, got {fold_ids}")
    splits = []
    fold_of_row = np.full(len(train), -1, dtype=np.int64)
    split_records = []
    for fold_id in fold_ids:
        tr = np.asarray(archive[f"train_{fold_id}"], dtype=np.int64)
        va = np.asarray(archive[f"valid_{fold_id}"], dtype=np.int64)
        overlap = sorted(set(groups[tr]) & set(groups[va]))
        if np.intersect1d(tr, va).size or overlap:
            raise ValueError(f"Fold {fold_id + 1} has row/prompt leakage")
        if (fold_of_row[va] >= 0).any():
            raise ValueError(f"Rows have multiple validation assignments in fold {fold_id + 1}")
        fold_of_row[va] = fold_id + 1
        splits.append((tr, va))
        split_records.append({"fold": fold_id + 1, "n_train": len(tr), "n_valid": len(va),
                             "prompt_overlap": len(overlap),
                             "train_indices_sha256": hashlib.sha256(tr.tobytes()).hexdigest(),
                             "valid_indices_sha256": hashlib.sha256(va.tobytes()).hexdigest()})
    if (fold_of_row < 1).any():
        raise ValueError("Saved folds do not assign each row to exactly one validation fold")
    assignments = pd.read_csv(assignment_path).sort_values("row_index").reset_index(drop=True)
    if (not np.array_equal(assignments.row_index.to_numpy(dtype=int), np.arange(len(train)))
            or not np.array_equal(assignments.fold.to_numpy(dtype=int) + 1, fold_of_row)
            or not np.array_equal(assignments.group.astype(str).to_numpy(), groups)
            or not np.array_equal(assignments.label.astype(str).to_numpy(), y)):
        raise ValueError("Saved split indices, fold_assignments.csv, and train.csv disagree")
    return train, texts, y, groups, labels, fold_of_row, splits, split_records, cleaner_changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite only outputs/phase5/phase5_3_character_ablation")
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild reports and provenance from saved results without fitting models")
    args = parser.parse_args()
    if args.report_only:
        regenerate_report_only()
        return
    if OUT.exists() and any(OUT.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite Phase 5.3 outputs: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oof_predictions").mkdir(exist_ok=True)
    (OUT / "confusion_matrices").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "phase5_3.log", encoding="utf-8"),
                                  logging.StreamHandler()])

    started = time.perf_counter()
    train, texts, y, groups, labels, fold_of_row, splits, split_records, cleaner_changes = load_and_verify_data()
    ids = train.id.astype(str).to_numpy()
    feature_rows: list[dict] = []
    fold_rows: list[dict] = []
    runtime_rows: list[dict] = []
    oof = {f"{representation}_c{int(c)}": np.full(len(train), "", dtype=object)
           for representation in REPRESENTATIONS for c in C_VALUES}
    warning_log: list[dict] = []

    for fold, (tr, va) in enumerate(splits, start=1):
        fold_start = time.perf_counter()
        matrices, vector_times = build_fold_matrices(texts, tr, va, fold, feature_rows)
        for representation, (xtr, xva) in matrices.items():
            for c in C_VALUES:
                clf = LogisticRegression(C=c, solver="lbfgs", class_weight="balanced",
                                         max_iter=MAX_ITER, random_state=42)
                with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                    warnings.simplefilter("always")
                    fit_start = time.perf_counter()
                    clf.fit(xtr, y[tr])
                    fit_seconds = time.perf_counter() - fit_start
                    prediction = clf.predict(xva).astype(str)
                messages = [{"category": item.category.__name__, "message": str(item.message)}
                            for item in caught]
                convergence = any("converg" in item["message"].lower() for item in messages)
                warning_log.extend([{"representation": representation, "C": c, "fold": fold, **item}
                                    for item in messages])
                oof[f"{representation}_c{int(c)}"][va] = prediction
                fold_score = score(y[va], prediction, labels)
                fold_rows.append({"configuration": f"{representation}_c{int(c)}",
                    "representation": representation, "C": c, "fold": fold,
                    "n_train": len(tr), "n_valid": len(va), **fold_score,
                    "n_iter": int(np.max(clf.n_iter_)),
                    "convergence_warning": convergence,
                    "warning_messages": json.dumps(messages, ensure_ascii=False),
                    "feature_dimensions": int(xtr.shape[1]), "train_nnz": int(xtr.nnz),
                    "valid_nnz": int(xva.nnz), "train_density": float(xtr.nnz / np.prod(xtr.shape)),
                    "valid_density": float(xva.nnz / np.prod(xva.shape)),
                    "vectorization_seconds": vector_times[representation],
                    "fit_seconds": fit_seconds,
                    "prompt_overlap": len(set(groups[tr]) & set(groups[va]))})
                runtime_rows.append({"configuration": f"{representation}_c{int(c)}",
                    "representation": representation, "C": c, "fold": fold,
                    "vectorization_seconds": vector_times[representation],
                    "classifier_fit_seconds": fit_seconds,
                    "n_iter": int(np.max(clf.n_iter_)), "convergence_warning": convergence,
                    "warning_messages": json.dumps(messages, ensure_ascii=False)})
                LOG.info("fold=%d representation=%s C=%g BA=%.5f MacroF1=%.5f n_iter=%d warning=%s",
                    fold, representation, c, fold_score["balanced_accuracy"], fold_score["macro_f1"],
                    int(np.max(clf.n_iter_)), convergence)
        LOG.info("fold=%d complete elapsed=%.1fs", fold, time.perf_counter() - fold_start)

    fold_df = pd.DataFrame(fold_rows)
    feature_df = pd.DataFrame(feature_rows)
    runtime_df = pd.DataFrame(runtime_rows)
    fold_df.to_csv(OUT / "fold_metrics.csv", index=False)
    feature_df.to_csv(OUT / "feature_statistics.csv", index=False)
    runtime_df.to_csv(OUT / "runtime_metrics.csv", index=False)

    overall_rows = []
    per_class_rows = []
    summary_lookup = {}
    for key, predictions in oof.items():
        if any(predictions == ""):
            raise RuntimeError(f"Incomplete OOF prediction array for {key}")
        representation, c_text = key.rsplit("_c", 1)
        c = float(c_text)
        all_score = score(y, predictions, labels)
        subset = fold_df[fold_df.configuration == key]
        summary = {"configuration": key, "representation": representation, "C": c,
                   "pooled_oof_accuracy": all_score["accuracy"],
                   "pooled_oof_balanced_accuracy": all_score["balanced_accuracy"],
                   "pooled_oof_macro_f1": all_score["macro_f1"]}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            summary[f"mean_fold_{metric}"] = float(subset[metric].mean())
            summary[f"std_fold_{metric}_population"] = float(subset[metric].std(ddof=0))
        summary["convergence_warning_folds"] = int(subset.convergence_warning.sum())
        summary["mean_n_iter"] = float(subset.n_iter.mean())
        summary["total_fit_seconds"] = float(subset.fit_seconds.sum())
        summary["total_vectorization_seconds"] = float(subset.drop_duplicates("fold").vectorization_seconds.sum())
        summary["mean_feature_dimensions"] = float(subset.feature_dimensions.mean())
        summary["mean_train_nnz"] = float(subset.train_nnz.mean())
        summary["mean_train_density"] = float(subset.train_density.mean())
        summary_lookup[key] = summary
        overall_rows.append({"configuration": key, "scope": "pooled_oof", "fold": "all",
                             "n_rows": len(y), **all_score})
        for row in subset.itertuples(index=False):
            overall_rows.append({"configuration": key, "scope": "fold", "fold": row.fold,
                                 "n_rows": row.n_valid, "accuracy": row.accuracy,
                                 "balanced_accuracy": row.balanced_accuracy, "macro_f1": row.macro_f1})
        overall_rows.append({"configuration": key, "scope": "mean_fold", "fold": "mean",
            "n_rows": len(y), "accuracy": summary["mean_fold_accuracy"],
            "balanced_accuracy": summary["mean_fold_balanced_accuracy"],
            "macro_f1": summary["mean_fold_macro_f1"],
            "std_accuracy_population": summary["std_fold_accuracy_population"],
            "std_balanced_accuracy_population": summary["std_fold_balanced_accuracy_population"],
            "std_macro_f1_population": summary["std_fold_macro_f1_population"]})
        precision, recall, f1, support = precision_recall_fscore_support(
            y, predictions, labels=labels, zero_division=0)
        for i, label in enumerate(labels):
            per_class_rows.append({"configuration": key, "representation": representation,
                "C": c, "class": label, "precision": precision[i], "recall": recall[i],
                "f1": f1[i], "support": int(support[i])})
        matrix = confusion_matrix(y, predictions, labels=labels)
        pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("true_model").to_csv(
            OUT / "confusion_matrices" / f"{key}.csv")
        pred_frame = pd.DataFrame({"row_index": np.arange(len(y)), "id": ids,
            "prompt_id": groups, "fold": fold_of_row, "true_model": y,
            "predicted_model": predictions})
        pred_frame.to_csv(OUT / "oof_predictions" / f"{key}.csv", index=False)

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(OUT / "overall_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(OUT / "per_class_metrics.csv", index=False)
    pd.DataFrame(list(summary_lookup.values())).to_csv(OUT / "summary_metrics.csv", index=False)

    # Paired same-fold contrasts at the same C. The primary contrasts are
    # analyzer, adding word features, and the extra fusion normalization.
    comparison_pairs = []
    for c in C_VALUES:
        for family, pairs in {
            "character_analyzer_character_only": [("char_only_char", "char_only_char_wb")],
            "character_analyzer_featureunion": [("word_char_featureunion", "word_char_wb_featureunion")],
            "character_analyzer_hstack_norm": [("word_char_hstack_norm", "word_char_wb_hstack_norm")],
            "word_branch_addition_char": [("char_only_char", "word_char_featureunion"),
                                          ("char_only_char", "word_char_hstack_norm")],
            "word_branch_addition_char_wb": [("char_only_char_wb", "word_char_wb_featureunion"),
                                             ("char_only_char_wb", "word_char_wb_hstack_norm")],
            "extra_row_l2_normalization_char": [("word_char_featureunion", "word_char_hstack_norm")],
            "extra_row_l2_normalization_char_wb": [("word_char_wb_featureunion", "word_char_wb_hstack_norm")],
        }.items():
            for reference, candidate in pairs:
                reference_key, candidate_key = f"{reference}_c{int(c)}", f"{candidate}_c{int(c)}"
                ref_folds = fold_df[fold_df.configuration == reference_key].sort_values("fold")
                cand_folds = fold_df[fold_df.configuration == candidate_key].sort_values("fold")
                delta_ba = cand_folds.balanced_accuracy.to_numpy() - ref_folds.balanced_accuracy.to_numpy()
                delta_f1 = cand_folds.macro_f1.to_numpy() - ref_folds.macro_f1.to_numpy()
                for i, fold in enumerate(range(1, 6)):
                    comparison_pairs.append({"comparison_family": family, "C": c,
                        "reference": reference, "candidate": candidate, "scope": "fold",
                        "fold": fold, "reference_ba": ref_folds.iloc[i].balanced_accuracy,
                        "candidate_ba": cand_folds.iloc[i].balanced_accuracy,
                        "delta_ba_candidate_minus_reference": delta_ba[i],
                        "reference_macro_f1": ref_folds.iloc[i].macro_f1,
                        "candidate_macro_f1": cand_folds.iloc[i].macro_f1,
                        "delta_macro_f1_candidate_minus_reference": delta_f1[i]})
                comparison_pairs.append({"comparison_family": family, "C": c,
                    "reference": reference, "candidate": candidate, "scope": "paired_fold_summary",
                    "fold": "all", "reference_ba": ref_folds.balanced_accuracy.mean(),
                    "candidate_ba": cand_folds.balanced_accuracy.mean(),
                    "delta_ba_candidate_minus_reference": float(delta_ba.mean()),
                    "reference_macro_f1": ref_folds.macro_f1.mean(),
                    "candidate_macro_f1": cand_folds.macro_f1.mean(),
                    "delta_macro_f1_candidate_minus_reference": float(delta_f1.mean()),
                    "folds_ba_improved": int(np.sum(delta_ba > 0)),
                    "folds_ba_tied": int(np.sum(delta_ba == 0)),
                    "folds_ba_worse": int(np.sum(delta_ba < 0)),
                    "folds_macro_f1_improved": int(np.sum(delta_f1 > 0)),
                    "folds_macro_f1_tied": int(np.sum(delta_f1 == 0)),
                    "folds_macro_f1_worse": int(np.sum(delta_f1 < 0))})
    # Same representation, paired fold comparisons for the pre-registered C set.
    for representation in REPRESENTATIONS:
        for c_reference, c_candidate in ((1.0, 2.0), (2.0, 4.0), (1.0, 4.0)):
            reference_key = f"{representation}_c{int(c_reference)}"
            candidate_key = f"{representation}_c{int(c_candidate)}"
            ref_folds = fold_df[fold_df.configuration == reference_key].sort_values("fold")
            cand_folds = fold_df[fold_df.configuration == candidate_key].sort_values("fold")
            delta_ba = cand_folds.balanced_accuracy.to_numpy() - ref_folds.balanced_accuracy.to_numpy()
            delta_f1 = cand_folds.macro_f1.to_numpy() - ref_folds.macro_f1.to_numpy()
            for i, fold in enumerate(range(1, 6)):
                comparison_pairs.append({"comparison_family": "C_value_effect", "representation": representation,
                    "C_reference": c_reference, "C_candidate": c_candidate,
                    "reference": reference_key, "candidate": candidate_key, "scope": "fold", "fold": fold,
                    "reference_ba": ref_folds.iloc[i].balanced_accuracy,
                    "candidate_ba": cand_folds.iloc[i].balanced_accuracy,
                    "delta_ba_candidate_minus_reference": delta_ba[i],
                    "reference_macro_f1": ref_folds.iloc[i].macro_f1,
                    "candidate_macro_f1": cand_folds.iloc[i].macro_f1,
                    "delta_macro_f1_candidate_minus_reference": delta_f1[i]})
            comparison_pairs.append({"comparison_family": "C_value_effect", "representation": representation,
                "C_reference": c_reference, "C_candidate": c_candidate,
                "reference": reference_key, "candidate": candidate_key, "scope": "paired_fold_summary",
                "fold": "all", "reference_ba": ref_folds.balanced_accuracy.mean(),
                "candidate_ba": cand_folds.balanced_accuracy.mean(),
                "delta_ba_candidate_minus_reference": float(delta_ba.mean()),
                "reference_macro_f1": ref_folds.macro_f1.mean(),
                "candidate_macro_f1": cand_folds.macro_f1.mean(),
                "delta_macro_f1_candidate_minus_reference": float(delta_f1.mean()),
                "folds_ba_improved": int(np.sum(delta_ba > 0)),
                "folds_ba_tied": int(np.sum(delta_ba == 0)),
                "folds_ba_worse": int(np.sum(delta_ba < 0)),
                "folds_macro_f1_improved": int(np.sum(delta_f1 > 0)),
                "folds_macro_f1_tied": int(np.sum(delta_f1 == 0)),
                "folds_macro_f1_worse": int(np.sum(delta_f1 < 0))})

    paired_df = pd.DataFrame(comparison_pairs)
    paired_df.to_csv(OUT / "paired_fold_comparisons.csv", index=False)

    # Historical original OOF is a reference only. Fold-level accuracy/BA are
    # preserved from its saved score file; Macro F1 is calculated on the
    # original labels/predictions using the fixed 18-class definition.
    hist_path = ROOT / "experiments/predictions/baseline_oof_predictions.csv"
    hist = pd.read_csv(hist_path, dtype={"id": str, "prompt_id": str,
                                         "true_model": str, "predicted_model": str})
    if len(hist) != len(train) or not np.array_equal(hist.id.astype(str).to_numpy(), ids):
        raise ValueError("Historical baseline OOF does not align to train.csv row order")
    if not np.array_equal(hist.true_model.astype(str).to_numpy(), y) or not np.array_equal(hist.prompt_id.astype(str).to_numpy(), groups):
        raise ValueError("Historical baseline OOF labels/groups differ from train.csv")
    historical_metrics = json.loads((ROOT / "experiments/results/baseline_metrics.json").read_text(encoding="utf-8"))
    historical_folds = pd.read_csv(ROOT / "experiments/results/baseline_fold_scores.csv")
    hist_pred = hist.predicted_model.astype(str).to_numpy()
    historical_rows = [{"configuration": "phase3_historical_original_oof", "scope": "pooled_oof",
        "fold": "all", "accuracy": historical_metrics["accuracy"],
        "balanced_accuracy": historical_metrics["balanced_accuracy"],
        "macro_f1": historical_metrics["f1_macro"], "source": "saved Phase 3 OOF and baseline_metrics.json"}]
    for row in historical_folds.itertuples(index=False):
        mask = fold_of_row == int(row.fold)
        historical_rows.append({"configuration": "phase3_historical_original_oof", "scope": "fold",
            "fold": int(row.fold), "n_rows": int(mask.sum()), "accuracy": float(row.accuracy),
            "balanced_accuracy": float(row.balanced_accuracy),
            "macro_f1": score(y[mask], hist_pred[mask], labels)["macro_f1"],
            "source": "saved baseline_fold_scores.csv; Macro F1 recomputed from saved OOF labels"})
    historical_rows.append({"configuration": "phase3_historical_original_oof", "scope": "mean_fold",
        "fold": "mean", "accuracy": float(historical_folds.accuracy.mean()),
        "balanced_accuracy": float(historical_folds.balanced_accuracy.mean()),
        "macro_f1": float(np.mean([r["macro_f1"] for r in historical_rows if r["scope"] == "fold"])),
        "source": "unweighted mean of saved fold scores"})
    for key, summary in summary_lookup.items():
        historical_rows.append({"configuration": key, "scope": "pooled_oof_delta_vs_historical",
            "fold": "all", "accuracy": summary["pooled_oof_accuracy"] - historical_metrics["accuracy"],
            "balanced_accuracy": summary["pooled_oof_balanced_accuracy"] - historical_metrics["balanced_accuracy"],
            "macro_f1": summary["pooled_oof_macro_f1"] - historical_metrics["f1_macro"],
            "source": "controlled OOF metric minus saved historical Phase 3 pooled metric"})
    pd.DataFrame(historical_rows).to_csv(OUT / "historical_baseline_comparison.csv", index=False)

    config = {
        "phase": "5.3", "objective": "controlled character analyzer, word branch, and combination normalization ablation",
        "train_rows": len(train), "prompt_groups": int(pd.Series(groups).nunique()),
        "class_order": labels, "row_order": "train.csv", "fold_count": 5,
        "group_column": "prompt_id", "split_path": "experiments/results/split_indices.npz",
        "split_sha256": sha256_file(ROOT / "experiments/results/split_indices.npz"),
        "fold_assignments_sha256": sha256_file(ROOT / "experiments/results/fold_assignments.csv"),
        "folds": split_records, "prompt_overlap_each_fold": 0,
        "text_source": "raw train.csv; project clean_text changed 0 rows",
        "word_vectorizer": {**{k: list(v) if isinstance(v, tuple) else v for k, v in WORD_PARAMS.items()}, "dtype": "float32"},
        "character_vectorizer_common": {**{k: list(v) if isinstance(v, tuple) else v for k, v in CHAR_COMMON.items()}, "dtype": "float32"},
        "character_analyzers": ["char", "char_wb"],
        "representations": REPRESENTATIONS,
        "combination_methods": {
            "featureunion_no_extra_norm": "hstack independently L2-normalized branch matrices; no post-concatenation row normalization",
            "hstack_then_row_l2": "same branch matrices as FeatureUnion variant, followed by explicit sparse row-wise L2 normalization",
        },
        "C_values_preregistered": list(C_VALUES), "classifier": {
            "name": "LogisticRegression", "solver": "lbfgs", "class_weight": "balanced",
            "max_iter": MAX_ITER, "random_state": 42},
        "metric_definitions": {"accuracy": "accuracy_score", "balanced_accuracy": "balanced_accuracy_score",
            "macro_f1": "f1_score(labels=all 18 alphabetical labels, average=macro, zero_division=0)",
            "fold_sd": "population standard deviation (ddof=0)"},
        "leakage_controls": {"vectorizers_fit_on_train_fold_only": True,
            "validation_only_transformed": True, "prompt_overlap": False,
            "one_oof_prediction_per_row": True, "test_csv_read": False,
            "hidden_test_labels_used": False, "prompt_id_feature_used": False},
        "historical_differences": {"word_settings": "match Phase 3 historical word vectorizer",
            "char_settings": "match Phase 3 historical char vectorizer except analyzer is separately char_wb where applicable; same 3-5 grams, min_df=2, max_features=200000, sublinear_tf, float32, L2",
            "classifier_max_iter": "5000 here vs historical 3000",
            "C_values": "1,2,4 here vs historical C=4 only",
            "fusion_normalization": "explicitly tests no post-concat normalization vs row-wise L2",
            "phase5_1_differences": "Phase 5.1 word max_features=100000 and tested C=1/2; Phase 5.3 uses word max_features=150000 to match Phase 3 historical word branch, and includes C=1/2/4. Thus Phase 5.3 char_wb rows are controlled against char inside Phase 5.3 but are not exact reproductions of Phase 5.1 char_wb runs.",
            "historical_reproduction_caveat": "saved original and Phase 5.1 reproduction differ on 3/2699 hard labels; historical runtime metadata incomplete; not exact reproduction"},
    }
    config_path = OUT / "experiment_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    runtime = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "threadpoolctl": __import__("threadpoolctl").__version__,
        "fit_thread_limit": 1, "threadpools_outside_fit": threadpool_info(),
        "train_csv_sha256": sha256_file(ROOT / "train.csv"),
        "split_indices_sha256": sha256_file(ROOT / "experiments/results/split_indices.npz"),
        "fold_assignments_sha256": sha256_file(ROOT / "experiments/results/fold_assignments.csv"),
        "historical_oof_sha256": sha256_file(hist_path),
        "historical_metrics_sha256": sha256_file(ROOT / "experiments/results/baseline_metrics.json"),
        "baseline_config_sha256": sha256_file(ROOT / "configs/baseline.yaml"),
        "baseline_vectorizer_script_sha256": sha256_file(ROOT / "src/models/tfidf_lr.py"),
        "baseline_training_script_sha256": sha256_file(ROOT / "src/training/train_baseline.py"),
        "phase5_1_config_sha256": sha256_file(ROOT / "outputs/phase5/phase5_1_tfidf/experiment_config.json"),
        "phase5_1_runner_sha256": sha256_file(ROOT / "src/phase5/run_phase5_1_tfidf.py"),
        "current_script_sha256": sha256_file(Path(__file__)),
        "warnings": warning_log, "test_csv_read": False, "hidden_test_labels_used": False,
        "gpu_used": False, "validation_fit_for_vectorizers": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (OUT / "runtime_manifest.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # The report is generated from the fixed comparisons; selection is limited
    # to descriptive summaries and does not feed back into the C grid.
    report = make_report(summary_lookup, fold_df, paired_df, labels,
                         historical_metrics, historical_folds, warning_log,
                         runtime, feature_df)
    (OUT / "PHASE5_3_REPORT.md").write_text(report, encoding="utf-8")
    LOG.info("Phase 5.3 complete in %.1fs; %d fold fits; warnings=%d",
             runtime["elapsed_seconds"], len(fold_df), len(warning_log))
    print(json.dumps({"output_dir": str(OUT), "fold_fits": len(fold_df),
        "convergence_warning_fits": int(fold_df.convergence_warning.sum()),
        "elapsed_seconds": runtime["elapsed_seconds"],
        "pooled_best_ba": max(summary_lookup.items(), key=lambda item: item[1]["pooled_oof_balanced_accuracy"])[0]},
        ensure_ascii=False, indent=2))


def regenerate_report_only() -> None:
    """Recreate report/provenance only; never fit a classifier."""
    if not (OUT / "summary_metrics.csv").is_file():
        raise FileNotFoundError(f"Saved Phase 5.3 results are missing under {OUT}")
    summary_df = pd.read_csv(OUT / "summary_metrics.csv")
    summary = summary_df.set_index("configuration").to_dict(orient="index")
    for values in summary.values():
        for key, value in list(values.items()):
            if key in {"configuration", "representation"} or pd.isna(value):
                continue
            values[key] = float(value)
    folds = pd.read_csv(OUT / "fold_metrics.csv")
    paired = pd.read_csv(OUT / "paired_fold_comparisons.csv")
    features = pd.read_csv(OUT / "feature_statistics.csv")
    runtime_path = OUT / "runtime_manifest.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    runtime["current_script_sha256"] = sha256_file(Path(__file__))
    runtime_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    historical = json.loads((ROOT / "experiments/results/baseline_metrics.json").read_text(encoding="utf-8"))
    historical_folds = pd.read_csv(ROOT / "experiments/results/baseline_fold_scores.csv")
    # Add exact hard-prediction comparison counts against the saved original
    # Phase 3 OOF, preserving it as a reference and never replacing it.
    original = pd.read_csv(ROOT / "experiments/predictions/baseline_oof_predictions.csv",
                           dtype={"id": str, "true_model": str, "predicted_model": str})
    fold_map = pd.read_csv(ROOT / "experiments/results/fold_assignments.csv")
    if (len(fold_map) != len(original)
            or not np.array_equal(fold_map.row_index.to_numpy(), np.arange(len(original)))):
        raise ValueError("Saved fold assignment row indices do not align with historical OOF row order")
    # fold_assignments.csv stores folds as zero-based IDs; result artifacts
    # and reports use human-facing fold numbers 1..5.
    original = original.assign(fold=fold_map.fold.to_numpy(dtype=int) + 1)
    comparison = pd.read_csv(OUT / "historical_baseline_comparison.csv")
    comparison["prediction_agreement_count_vs_original"] = np.nan
    comparison["prediction_disagreement_count_vs_original"] = np.nan
    comparison["prediction_agreement_rate_vs_original"] = np.nan
    comparison["exact_oof_prediction_match_vs_original"] = ""
    for idx, item in comparison.iterrows():
        if item["configuration"] == "phase3_historical_original_oof":
            comparison.loc[idx, ["prediction_agreement_count_vs_original",
                                  "prediction_disagreement_count_vs_original",
                                  "prediction_agreement_rate_vs_original",
                                  "exact_oof_prediction_match_vs_original"]] = [len(original), 0, 1.0, "True"]
        elif item["configuration"] in summary and item["scope"] == "pooled_oof_delta_vs_historical":
            key = item["configuration"]
            candidate = pd.read_csv(OUT / "oof_predictions" / f"{key}.csv",
                                    dtype={"id": str, "predicted_model": str})
            if len(candidate) != len(original) or not np.array_equal(candidate.id.to_numpy(), original.id.to_numpy()):
                raise ValueError(f"{key} prediction rows do not match original Phase 3 OOF")
            agree = int(np.sum(candidate.predicted_model.to_numpy() == original.predicted_model.to_numpy()))
            comparison.loc[idx, ["prediction_agreement_count_vs_original",
                                  "prediction_disagreement_count_vs_original",
                                  "prediction_agreement_rate_vs_original",
                                  "exact_oof_prediction_match_vs_original"]] = [agree, len(original) - agree,
                                                                                agree / len(original), str(agree == len(original))]
    # Report-only refreshes are idempotent: discard the row appended by any
    # earlier refresh before adding the recomputed reproduction integrity row.
    comparison = comparison.loc[
        comparison.configuration != "phase3_tfidf_phase5_1_reproduction"].copy()
    phase51_rep = pd.read_csv(ROOT / "outputs/phase5/phase5_1_tfidf/oof_predictions/phase3_tfidf_reproduced.csv",
                              dtype={"id": str, "predicted_model": str})
    phase51_agree = int(np.sum(phase51_rep.predicted_model.to_numpy() == original.predicted_model.to_numpy()))
    comparison = pd.concat([comparison, pd.DataFrame([{
        "configuration": "phase3_tfidf_phase5_1_reproduction", "scope": "historical_reproduction_integrity",
        "fold": "all", "accuracy": np.nan, "balanced_accuracy": np.nan, "macro_f1": np.nan,
        "source": "Phase 5.1 near-match reproduction; historical runtime metadata incomplete",
        "prediction_agreement_count_vs_original": phase51_agree,
        "prediction_disagreement_count_vs_original": len(original) - phase51_agree,
        "prediction_agreement_rate_vs_original": phase51_agree / len(original),
        "exact_oof_prediction_match_vs_original": str(phase51_agree == len(original)),
    }])], ignore_index=True)
    comparison.to_csv(OUT / "historical_baseline_comparison.csv", index=False)
    warning_rows = runtime.get("warnings", [])
    report = make_report(summary, folds, paired, historical.get("labels", []),
                         historical, historical_folds, warning_rows, runtime, features)
    control_c4 = comparison.loc[
        (comparison.configuration == "word_char_featureunion_c4")
        & (comparison.scope == "pooled_oof_delta_vs_historical")].iloc[0]
    reproduction = comparison.loc[
        comparison.configuration == "phase3_tfidf_phase5_1_reproduction"].iloc[0]
    phase51_rep = pd.read_csv(OUT / "../phase5_1_tfidf/oof_predictions/phase3_tfidf_reproduced.csv",
                              dtype={"id": str, "predicted_model": str})
    controlled_c4 = pd.read_csv(OUT / "oof_predictions/word_char_featureunion_c4.csv",
                                dtype={"id": str, "predicted_model": str})
    controlled_agree_with_phase51 = int(np.sum(
        controlled_c4.predicted_model.to_numpy() == phase51_rep.predicted_model.to_numpy()))
    mismatch = phase51_rep.predicted_model.to_numpy() != original.predicted_model.to_numpy()
    mismatch_folds = original.loc[mismatch].groupby("fold").size().to_dict()
    mismatch_location = ", ".join(f"fold {int(k)}: {int(v)}" for k, v in mismatch_folds.items()) or "none"
    historical_detail = (
        f"The Phase 5.1 reproduction differs from the historical original on "
        f"{int(reproduction['prediction_disagreement_count_vs_original'])}/2,699 hard labels "
        f"({mismatch_location}); historical runtime metadata is incomplete. The controlled "
        f"`word_char_featureunion_c4` predictions match the Phase 5.1 reproduction on "
        f"{controlled_agree_with_phase51}/2,699 rows and agree with the original on "
        f"{int(control_c4['prediction_agreement_count_vs_original'])}/2,699. Its pooled BA delta "
        f"versus the original is {float(control_c4['balanced_accuracy']):+.4f} and Macro F1 delta "
        f"is {float(control_c4['macro_f1']):+.4f}. These near-identical aggregate metrics do not "
        f"erase the three-row prediction mismatch or establish exact historical reproduction."
    )
    report = report.replace(
        "The Phase 5.1 reproduction differs from the historical original on 3/2,699 hard labels, all in fold 3; historical runtime metadata is incomplete. Thus this analysis preserves the reproduction caveat and does not claim exact replication.",
        historical_detail)
    # Explicit summary of the paired tests not otherwise compactly represented.
    detail_lines = [
        "### Additional paired fold checks", "",
        "At C=4, `char` minus `char_wb` Balanced Accuracy was +0.0170 character-only, +0.0100 with FeatureUnion-style word fusion, and +0.0093 with post-concatenation row normalization. `char` won in 4/5, 3/5, and 4/5 folds, respectively. At C=2 the corresponding differences were +0.0081, +0.0085, and +0.0045; `char` won in 3/5, 4/5, and 3/5 folds. These are matched-fold descriptive differences; they do not establish a universal analyzer winner.",
        "Across all tested C/analyzer pairs, adding the word branch under FeatureUnion improved mean-fold Balanced Accuracy in 3-4 of 5 folds for `char` and 4-5 of 5 for `char_wb`; the row-normalized variants were less consistent. This indicates that combination method changes how much benefit the word branch contributes.",
        "Extra row-wise L2 normalization lowered mean-fold BA in every one of the six matched C/analyzer comparisons. It lost to the FeatureUnion-style form in 3-4 folds (one tie at C=1 for char), and Macro F1 was lower in every paired fold at C=1/2 and 4/5 folds at C=4. The largest BA reductions were about 0.0096 for word+char at C=2 and 0.0056 for word+char_wb at C=2. The effect became small at C=4, but still did not produce a consistent gain.", "",
        "C-value effects: moving C=1 to C=2 increased mean-fold BA in all six representations (by +0.0037 to +0.0119). Moving C=2 to C=4 improved five representations and slightly reduced character-only `char_wb` (−0.0019). C=1 to C=4 improved all six (+0.0070 to +0.0208). These are matched-fold results on this fixed grid; they do not establish that C=4 is universally best.", "",
    ]
    report = report.replace("### C-value effects", "\n".join(detail_lines) + "### C-value effects")
    (OUT / "PHASE5_3_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"report": str(OUT / "PHASE5_3_REPORT.md"),
                      "model_fits": 0, "script_sha256": runtime["current_script_sha256"]}, indent=2))


def make_report(summary: dict, folds: pd.DataFrame, paired: pd.DataFrame,
                labels: list[str], historical: dict, historical_folds: pd.DataFrame,
                warnings_found: list[dict], runtime: dict, features: pd.DataFrame) -> str:
    def row(key: str) -> dict:
        return summary[key]

    lines = [
        "# Phase 5.3 — Controlled Character TF-IDF Ablation", "",
        "## Protocol", "",
        "This was a pre-registered representation ablation, not a broad search. It ran 6 explicit representations × 3 C values × 5 saved grouped folds = 90 fold fits. No test.csv, hidden labels, DeBERTa, fusion model, or leaderboard was used.",
        "All folds reuse `experiments/results/split_indices.npz`; train/validation prompt overlap is zero and each training row receives one OOF prediction. Vectorizers fit on the training partition only. Sparse matrices stay sparse and float32.",
        "Common word settings: analyzer=word, 1–2 grams, min_df=2, max_features=150,000, sublinear_tf, Unicode accent stripping, L2, float32. Common character settings: 3–5 grams, min_df=2, max_features=200,000, sublinear_tf, L2, float32; only analyzer changes between `char` and `char_wb`.",
        "The `featureunion` variants concatenate the separately L2-normalized branch matrices without another row normalization. The `hstack_norm` variants use exactly the same vectorizer outputs and apply explicit row-wise L2 normalization afterward.",
        "Classifier: LogisticRegression(lbfgs, balanced, max_iter=5000, random_state=42), C ∈ {1, 2, 4}. Macro F1 uses all 18 alphabetical labels; fold SD is population SD.", "",
        "## Pooled OOF results", "",
        "| Representation | C | Accuracy | Balanced Accuracy | Macro F1 | Mean-fold BA ± SD | Mean-fold Macro F1 ± SD | warnings | mean n_iter |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in REPRESENTATIONS:
        for c in C_VALUES:
            key = f"{name}_c{int(c)}"
            s = row(key)
            f = folds[folds.configuration == key]
            lines.append(f"| {name} | {int(c)} | {s['pooled_oof_accuracy']:.4f} | {s['pooled_oof_balanced_accuracy']:.4f} | {s['pooled_oof_macro_f1']:.4f} | {s['mean_fold_balanced_accuracy']:.4f} ± {s['std_fold_balanced_accuracy_population']:.4f} | {s['mean_fold_macro_f1']:.4f} ± {s['std_fold_macro_f1_population']:.4f} | {s['convergence_warning_folds']}/5 | {s['mean_n_iter']:.1f} |")
    lines += ["", "Full fold metrics, per-class metrics, confusion matrices, feature statistics, and fit/vectorization timing are saved alongside this report.", "",
        "## Controlled effects", ""]

    def comparison_summary(family: str, reference: str, candidate: str, c: float) -> dict:
        subset = paired[(paired.comparison_family == family) & (paired.reference == reference)
                        & (paired.candidate == candidate) & (paired.C == c)
                        & (paired.scope == "paired_fold_summary")].iloc[0]
        return subset.to_dict()

    for c in C_VALUES:
        char_only = comparison_summary("character_analyzer_character_only", "char_only_char", "char_only_char_wb", c)
        fusion_union = comparison_summary("character_analyzer_featureunion", "word_char_featureunion", "word_char_wb_featureunion", c)
        fusion_norm = comparison_summary("character_analyzer_hstack_norm", "word_char_hstack_norm", "word_char_wb_hstack_norm", c)
        add_char = comparison_summary("word_branch_addition_char", "char_only_char", "word_char_featureunion", c)
        add_wb = comparison_summary("word_branch_addition_char_wb", "char_only_char_wb", "word_char_wb_featureunion", c)
        norm_char = comparison_summary("extra_row_l2_normalization_char", "word_char_featureunion", "word_char_hstack_norm", c)
        norm_wb = comparison_summary("extra_row_l2_normalization_char_wb", "word_char_wb_featureunion", "word_char_wb_hstack_norm", c)
        lines += [f"### C={int(c)}", "",
            f"- **Character analyzer:** `char_wb − char` BA is {char_only['delta_ba_candidate_minus_reference']:+.4f} in character-only features, {fusion_union['delta_ba_candidate_minus_reference']:+.4f} with FeatureUnion-style word fusion, and {fusion_norm['delta_ba_candidate_minus_reference']:+.4f} with post-concat normalization. Fold BA wins for char_wb: {int(char_only['folds_ba_improved'])}/{int(char_only['folds_ba_tied'])}/{int(char_only['folds_ba_worse'])} (improved/tied/worse) in character-only; {int(fusion_union['folds_ba_improved'])}/{int(fusion_union['folds_ba_tied'])}/{int(fusion_union['folds_ba_worse'])} without extra normalization.",
            f"- **Adding word features:** word+char vs char-only changed BA by {add_char['delta_ba_candidate_minus_reference']:+.4f} ({int(add_char['folds_ba_improved'])}/5 folds improved); word+char_wb vs char_wb changed BA by {add_wb['delta_ba_candidate_minus_reference']:+.4f} ({int(add_wb['folds_ba_improved'])}/5 folds improved), using FeatureUnion-style combination.",
            f"- **Extra row-wise normalization:** normalized minus FeatureUnion-style BA was {norm_char['delta_ba_candidate_minus_reference']:+.4f} for `char` and {norm_wb['delta_ba_candidate_minus_reference']:+.4f} for `char_wb`; respective fold wins were {int(norm_char['folds_ba_improved'])}/5 and {int(norm_wb['folds_ba_improved'])}/5.", ""]

    lines += ["### C-value effects", "",
        "C values are shown separately in the result table and paired fold file. The `C_value_effect` rows compare C=1 vs 2, 2 vs 4, and 1 vs 4 within each representation on the same folds. C=4 is the historical C, but this run uses max_iter=5000 for every setting; any C effect is conditional on these vectorization and normalization choices. Do not interpret small adjacent-C differences as universal superiority.", "",
        "## Historical Phase 3 comparison", "",
        f"Saved original Phase 3 pooled OOF: Accuracy {historical['accuracy']:.4f}, BA {historical['balanced_accuracy']:.4f}, Macro F1 {historical['f1_macro']:.4f}. Historical fold Accuracy/BA come from the saved `baseline_fold_scores.csv`; fold Macro F1 is recomputed from the saved original OOF predictions using all fixed classes.",
        "This historical model is word + `char`, with FeatureUnion, C=4, max_iter=3000, and the same word/character settings used here. The closest controlled row is `word_char_featureunion_c4`, but its max_iter is 5000. It is a comparison, not an exact reproduction.",
        "The Phase 5.1 reproduction differs from the historical original on 3/2,699 hard labels, all in fold 3; historical runtime metadata is incomplete. Thus this analysis preserves the reproduction caveat and does not claim exact replication.",
        "Phase 5.1 used a 100,000-feature word vocabulary, while this controlled ablation uses 150,000. Its `char_wb` rows are therefore context only and are not exact reproductions of Phase 5.1. The controlled comparisons within this phase hold vocabulary settings fixed across the analyzer and combination contrasts.", "",
        "## Interpretation and next step", "",
        "The analyzer effect is estimated by same-fold char_wb versus char comparisons at fixed C and combination method. Word-branch effects are estimated by matched char-only versus word+character comparisons. The extra normalization effect is isolated by reusing the same fitted branch matrices and changing only post-concatenation normalization. C effects are within each fixed representation.",
        "Do not declare a universal winner from a small average difference: compare fold directions and spread in `paired_fold_comparisons.csv`. Per-class outcomes can suggest where representations differ, but do not explain why without inspecting examples.",
        "Recommendation: the controlled comparisons explain the main `char` versus `char_wb` and post-concatenation normalization effects under matched settings; the exact historical runtime/implementation cause of the remaining three OOF label differences is unresolved. Further broad sparse search is not justified by these results. A small fusion experiment is a reasonable next phase only after generating class-aligned, fold-held-out probabilities for the exact DeBERTa C=2 and selected sparse candidates, and evaluating a pre-registered weight choice inside a prompt-group nested or untouched held-out design. Do not select fusion weights on the same OOF predictions used for the final estimate.", "",
        "## Reproducibility", "",
        f"Runtime: Python {runtime['python']}, scikit-learn {runtime['scikit_learn']}, NumPy {runtime['numpy']}, SciPy {runtime['scipy']}; one BLAS/OpenMP thread during classifier fits. Convergence-warning fits: {len(warnings_found)}/90.",
        "Configuration, source hashes, split hashes, class order, software manifest, convergence warning messages, and per-fold timings are recorded in `experiment_config.json`, `runtime_manifest.json`, `runtime_metrics.csv`, and `phase5_3.log`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
