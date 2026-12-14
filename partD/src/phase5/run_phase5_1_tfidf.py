"""Leakage-safe Phase 5.1 word/character TF-IDF grouped CV experiments."""
from __future__ import annotations

import hashlib
import json
import logging
import platform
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase5/phase5_1_tfidf"
LOGGER = logging.getLogger("phase5_1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(n_classes),
                                   average="macro", zero_division=0)),
    }


def matrix_stats(matrix, fold: int, representation: str, partition: str,
                 vectorization_seconds: float = 0.0) -> dict:
    return {
        "fold": fold, "representation": representation, "partition": partition,
        "rows": int(matrix.shape[0]), "feature_dimensions": int(matrix.shape[1]),
        "nnz": int(matrix.nnz), "density": float(matrix.nnz / np.prod(matrix.shape)),
        "dtype": str(matrix.dtype), "sparse_format": matrix.getformat(),
        "vectorization_seconds": vectorization_seconds,
    }


def fit_predict(matrix_train, y_train, matrix_valid, c: float):
    classifier = LogisticRegression(C=c, max_iter=5000, class_weight="balanced",
                                   solver="lbfgs", random_state=42)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        started = time.perf_counter()
        classifier.fit(matrix_train, y_train)
        fit_seconds = time.perf_counter() - started
        predictions = classifier.predict(matrix_valid).astype(np.int64)
    messages = [f"{item.category.__name__}: {item.message}" for item in caught]
    return predictions, int(classifier.n_iter_[0]), fit_seconds, messages


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite Phase 5.1 outputs: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oof_predictions").mkdir()
    (OUT / "logs").mkdir()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "logs/phase5_1.log", encoding="utf-8"),
                                   logging.StreamHandler()])

    train_path = ROOT / "train.csv"
    split_path = ROOT / "experiments/results/split_indices.npz"
    assignments_path = ROOT / "experiments/results/fold_assignments.csv"
    train = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str, "model": str})
    if not {"id", "prompt_id", "text", "model"}.issubset(train.columns):
        raise ValueError("train.csv is missing a required column")
    if train[["id", "prompt_id", "text", "model"]].isna().any().any():
        raise ValueError("train.csv contains null values in required columns")
    if len(train) != 2699 or train.prompt_id.nunique() != 150 or train.model.nunique() != 18:
        raise ValueError("Dataset dimensions differ from verified metadata")
    texts = train.text.astype(str)
    from src.data.preprocessing import clean_text
    cleaner_changes = sum(text != clean_text(text) for text in texts)
    if cleaner_changes:
        raise ValueError(f"Project text cleaner changes {cleaner_changes} rows; inspect before running")

    labels = sorted(train.model.astype(str).unique().tolist())
    label_to_id = {name: index for index, name in enumerate(labels)}
    y = train.model.astype(str).map(label_to_id).to_numpy(dtype=np.int64)
    y_names = train.model.astype(str).to_numpy()
    groups = train.prompt_id.astype(str).to_numpy()
    ids = train.id.astype(str).to_numpy()

    split_archive = np.load(split_path)
    fold_ids = sorted(int(key.rsplit("_", 1)[1]) for key in split_archive.files if key.startswith("valid_"))
    splits = [(np.asarray(split_archive[f"train_{i}"], dtype=np.int64),
               np.asarray(split_archive[f"valid_{i}"], dtype=np.int64)) for i in fold_ids]
    validation_fold = np.full(len(train), -1, dtype=np.int64)
    for fold, (tr, va) in enumerate(splits, start=1):
        if np.intersect1d(tr, va).size or set(groups[tr]).intersection(groups[va]):
            raise ValueError(f"Fold {fold} has row or prompt leakage")
        if (validation_fold[va] >= 0).any():
            raise ValueError(f"Fold {fold} duplicates OOF assignments")
        validation_fold[va] = fold
    if len(splits) != 5 or (validation_fold < 1).any():
        raise ValueError("Original split must contain five folds and assign each row exactly once")
    assignments = pd.read_csv(assignments_path).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(assignments.row_index.to_numpy(), np.arange(len(train))):
        raise ValueError("fold_assignments.csv row index mismatch")
    if not np.array_equal(assignments.fold.to_numpy(dtype=np.int64) + 1, validation_fold):
        raise ValueError("fold_assignments.csv and saved split indices disagree")
    if not np.array_equal(assignments.group.astype(str).to_numpy(), groups) or not np.array_equal(assignments.label.astype(str).to_numpy(), y_names):
        raise ValueError("fold_assignments.csv labels/groups do not match train.csv")

    # Step 0: reproduce the exact historical Part D word + char FeatureUnion configuration.
    old_path = ROOT / "experiments/predictions/baseline_oof_predictions.csv"
    old_oof = pd.read_csv(old_path, dtype={"id": str, "prompt_id": str,
                                           "true_model": str, "predicted_model": str})
    if (len(old_oof) != len(train) or not np.array_equal(old_oof.id.to_numpy(), ids)
            or not np.array_equal(old_oof.prompt_id.to_numpy(), groups)
            or not np.array_equal(old_oof.true_model.to_numpy(), y_names)):
        raise ValueError("Historical baseline OOF rows do not match train.csv")
    historical_metrics = json.loads((ROOT / "experiments/results/baseline_metrics.json").read_text(encoding="utf-8"))
    old_fold_metrics = pd.read_csv(ROOT / "experiments/results/baseline_fold_scores.csv")
    old_word_params = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=150000,
                           sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    old_char_params = dict(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=200000,
                           sublinear_tf=True, dtype=np.float32)
    legacy_oof = np.full(len(train), -1, dtype=np.int64)
    legacy_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        vector_start = time.perf_counter()
        old_word = TfidfVectorizer(**old_word_params)
        old_char = TfidfVectorizer(**old_char_params)
        xtr_w = old_word.fit_transform(texts.iloc[tr]); xva_w = old_word.transform(texts.iloc[va])
        xtr_c = old_char.fit_transform(texts.iloc[tr]); xva_c = old_char.transform(texts.iloc[va])
        xtr = hstack([xtr_w, xtr_c], format="csr", dtype=np.float32)
        xva = hstack([xva_w, xva_c], format="csr", dtype=np.float32)
        vector_seconds = time.perf_counter() - vector_start
        classifier = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced",
                                        solver="lbfgs", random_state=42)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter("always")
            fit_start = time.perf_counter(); classifier.fit(xtr, y[tr]); fit_seconds = time.perf_counter() - fit_start
            predictions = classifier.predict(xva).astype(np.int64)
        messages = [f"{item.category.__name__}: {item.message}" for item in caught]
        legacy_oof[va] = predictions
        legacy_score = score(y[va], predictions, len(labels))
        legacy_rows.append({"fold": fold, "n_train": len(tr), "n_valid": len(va), **legacy_score,
                            "n_iter": int(classifier.n_iter_[0]),
                            "convergence_warning": any("converg" in x.lower() for x in messages),
                            "warning_messages": json.dumps(messages, ensure_ascii=False),
                            "fit_seconds": fit_seconds, "vectorization_seconds": vector_seconds,
                            "n_features": xtr.shape[1], "word_features": len(old_word.vocabulary_),
                            "char_features": len(old_char.vocabulary_), "train_nnz": int(xtr.nnz),
                            "valid_nnz": int(xva.nnz), "train_density": xtr.nnz / np.prod(xtr.shape),
                            "valid_density": xva.nnz / np.prod(xva.shape),
                            "prompt_overlap": len(set(groups[tr]).intersection(groups[va]))})
        LOGGER.info("Historical reproduction fold %d/5: BA=%.5f F1=%.5f n_iter=%d warning=%s",
                    fold, legacy_score["balanced_accuracy"], legacy_score["macro_f1"],
                    int(classifier.n_iter_[0]), legacy_rows[-1]["convergence_warning"])
    if (legacy_oof < 0).any():
        raise RuntimeError("Historical reproduction OOF is incomplete")
    legacy_names = np.asarray([labels[index] for index in legacy_oof], dtype=object)
    old_pred_names = old_oof.predicted_model.astype(str).to_numpy()
    legacy_diff = legacy_names != old_pred_names
    legacy_frame = pd.DataFrame({"row_index": np.arange(len(train)), "id": ids, "prompt_id": groups,
                                 "fold": validation_fold, "true_model": y_names,
                                 "predicted_model": legacy_names})
    legacy_frame.to_csv(OUT / "oof_predictions/phase3_tfidf_reproduced.csv", index=False)
    legacy_frame.loc[legacy_diff].assign(historical_prediction=old_pred_names[legacy_diff]).to_csv(
        OUT / "oof_predictions/phase3_tfidf_reproduction_differences.csv", index=False)
    legacy_pooled = score(y, legacy_oof, len(labels))
    legacy_mean = {m: float(np.mean([r[m] for r in legacy_rows])) for m in ("accuracy", "balanced_accuracy", "macro_f1")}
    legacy_std = {m: float(np.std([r[m] for r in legacy_rows], ddof=0)) for m in ("accuracy", "balanced_accuracy", "macro_f1")}
    legacy_reproduction = {
        "exact_oof_prediction_match": bool(not legacy_diff.any()), "prediction_differences": int(legacy_diff.sum()),
        "historical_saved_pooled_metrics": {"accuracy": historical_metrics["accuracy"],
            "balanced_accuracy": historical_metrics["balanced_accuracy"], "macro_f1": historical_metrics["f1_macro"]},
        "reproduced_pooled_metrics": legacy_pooled, "reproduced_mean_fold_metrics": legacy_mean,
        "reproduced_fold_metric_std_population": legacy_std, "fold_rows": legacy_rows,
        "historical_fold_scores": old_fold_metrics.to_dict(orient="records"),
    }
    (OUT / "phase3_tfidf_reproduction.json").write_text(json.dumps(legacy_reproduction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    config = {
        "phase": "5.1", "objective": "word, char_wb, and fused sparse TF-IDF grouped CV",
        "training_rows": len(train), "prompt_groups": int(pd.Series(groups).nunique()),
        "classes": labels, "class_order": "alphabetical", "row_order": "original train.csv order",
        "split_file": str((ROOT / "experiments/results/split_indices.npz").relative_to(ROOT)),
        "split_sha256": sha256_file(ROOT / "experiments/results/split_indices.npz"),
        "folds": 5, "group_column": "prompt_id", "hidden_test_labels_used": False,
        "text_preprocessing": {"source": "raw train.csv text", "project_clean_text_changed_rows": cleaner_changes,
                               "case_punctuation_whitespace_normalized": False},
        "representations": {
            "word": {"analyzer": "word", "ngram_range": [1, 2], "min_df": 2, "max_features": 100000,
                     "sublinear_tf": True, "dtype": "float32", "norm": "l2"},
            "char_wb": {"analyzer": "char_wb", "ngram_range": [3, 5], "min_df": 2, "max_features": 200000,
                        "sublinear_tf": True, "dtype": "float32", "norm": "l2"},
            "word_char_wb": {"method": "scipy sparse hstack", "matrix_format": "CSR",
                             "dtype": "float32", "post_concat_normalization": "row-wise L2"}},
        "classifier_configs": [{"C": c, "max_iter": 5000, "class_weight": "balanced",
                                "solver": "lbfgs", "random_state": 42} for c in (1.0, 2.0)],
        "metrics": {"accuracy": "accuracy_score", "balanced_accuracy": "balanced_accuracy_score",
                    "macro_f1": "f1_score(labels=np.arange(18), average='macro', zero_division=0)",
                    "fold_standard_deviation_ddof": 0, "mean_fold_separate_from_pooled_oof": True},
        "leakage_controls": {"vectorizer_fit_on_fold_train_only": True,
                             "validation_only_transformed": True, "prompt_group_overlap": False,
                             "one_oof_prediction_per_row": True},
        "historical_phase3_tfidf": {"word_analyzer": "word", "word_ngram_range": [1, 2],
            "word_min_df": 2, "word_max_features": 150000, "word_strip_accents": "unicode",
            "char_analyzer": "char", "char_ngram_range": [3, 5], "char_min_df": 2,
            "char_max_features": 200000, "combiner": "FeatureUnion",
            "classifier": {"C": 4.0, "max_iter": 3000, "class_weight": "balanced",
                           "solver": "lbfgs", "random_state": 42}},
        "references": {"phase4_3_c2_oof_ba": 0.37597066865523243,
                       "phase4_3_c2_oof_macro_f1": 0.371702339085525,
                       "phase4_c2_public_score_owner_reported": 0.347},
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    started = time.perf_counter()
    configurations = [(rep, c) for rep in ("word", "char_wb", "word_char_wb") for c in (1.0, 2.0)]
    oof_by_config = {f"{rep}_c{int(c)}": np.full(len(train), -1, dtype=np.int64)
                     for rep, c in configurations}
    fold_rows: list[dict] = []
    feature_rows: list[dict] = []
    for fold, (tr, va) in enumerate(splits, start=1):
        LOGGER.info("Vectorizing fold %d/5: train=%d valid=%d", fold, len(tr), len(va))
        fold_start = time.perf_counter()
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                               max_features=100000, sublinear_tf=True,
                               dtype=np.float32, norm="l2")
        t0 = time.perf_counter()
        xtr_word = word.fit_transform(texts.iloc[tr]); xva_word = word.transform(texts.iloc[va])
        word_seconds = time.perf_counter() - t0
        feature_rows += [matrix_stats(xtr_word, fold, "word", "train", word_seconds),
                         matrix_stats(xva_word, fold, "word", "validation")]

        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                               max_features=200000, sublinear_tf=True,
                               dtype=np.float32, norm="l2")
        t0 = time.perf_counter()
        xtr_char = char.fit_transform(texts.iloc[tr]); xva_char = char.transform(texts.iloc[va])
        char_seconds = time.perf_counter() - t0
        feature_rows += [matrix_stats(xtr_char, fold, "char_wb", "train", char_seconds),
                         matrix_stats(xva_char, fold, "char_wb", "validation")]

        xtr_fused = normalize(hstack([xtr_word, xtr_char], format="csr", dtype=np.float32), norm="l2", copy=False)
        xva_fused = normalize(hstack([xva_word, xva_char], format="csr", dtype=np.float32), norm="l2", copy=False)
        feature_rows += [matrix_stats(xtr_fused, fold, "word_char_wb", "train"),
                         matrix_stats(xva_fused, fold, "word_char_wb", "validation")]
        matrix_by_rep = {"word": (xtr_word, xva_word), "char_wb": (xtr_char, xva_char),
                         "word_char_wb": (xtr_fused, xva_fused)}

        for representation, c in configurations:
            key = f"{representation}_c{int(c)}"
            xtr, xva_matrix = matrix_by_rep[representation]
            pred, n_iter, fit_seconds, messages = fit_predict(xtr, y[tr], xva_matrix, c)
            if (oof_by_config[key][va] >= 0).any():
                raise RuntimeError(f"Duplicate OOF assignment for {key}, fold {fold}")
            oof_by_config[key][va] = pred
            fold_score = score(y[va], pred, len(labels))
            fold_rows.append({"configuration": key, "representation": representation, "C": c,
                "fold": fold, "n_train": len(tr), "n_valid": len(va), **fold_score,
                "n_iter": n_iter, "convergence_warning": any("converg" in msg.lower() for msg in messages),
                "warning_messages": json.dumps(messages, ensure_ascii=False), "fit_seconds": fit_seconds,
                "vectorization_seconds": word_seconds if representation == "word" else
                    char_seconds if representation == "char_wb" else word_seconds + char_seconds,
                "features": xtr.shape[1], "train_nnz": int(xtr.nnz), "valid_nnz": int(xva_matrix.nnz),
                "train_density": float(xtr.nnz / np.prod(xtr.shape)),
                "valid_density": float(xva_matrix.nnz / np.prod(xva_matrix.shape)),
                "prompt_overlap": len(set(groups[tr]).intersection(groups[va]))})
            LOGGER.info("%s fold %d/5 C=%g BA=%.5f MacroF1=%.5f n_iter=%d convergence_warning=%s",
                representation, fold, c, fold_score["balanced_accuracy"], fold_score["macro_f1"],
                n_iter, fold_rows[-1]["convergence_warning"])
        LOGGER.info("Fold %d/5 completed in %.1fs", fold, time.perf_counter() - fold_start)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(OUT / "feature_statistics.csv", index=False)
    summary_rows = []
    for key, pred in oof_by_config.items():
        if (pred < 0).any():
            raise RuntimeError(f"Incomplete OOF predictions in {key}: {(pred < 0).sum()} rows missing")
        representation, c_text = key.rsplit("_c", 1)
        c = float(c_text)
        pred_names = np.asarray([labels[index] for index in pred], dtype=object)
        pd.DataFrame({"row_index": np.arange(len(train)), "id": ids, "prompt_id": groups,
                      "fold": validation_fold, "true_model": y_names,
                      "predicted_model": pred_names}).to_csv(OUT / f"oof_predictions/{key}.csv", index=False)
        subset = fold_df[fold_df.configuration == key]
        pooled = score(y, pred, len(labels))
        stats = pd.DataFrame(feature_rows)
        train_stats = stats[(stats.representation == representation) & (stats.partition == "train")]
        summary_rows.append({"candidate": key, "source_type": "new experiment",
            "representation": representation, "C": c,
            "mean_fold_accuracy": subset.accuracy.mean(), "std_fold_accuracy_population": subset.accuracy.std(ddof=0),
            "mean_fold_balanced_accuracy": subset.balanced_accuracy.mean(),
            "std_fold_balanced_accuracy_population": subset.balanced_accuracy.std(ddof=0),
            "mean_fold_macro_f1": subset.macro_f1.mean(), "std_fold_macro_f1_population": subset.macro_f1.std(ddof=0),
            "pooled_oof_accuracy": pooled["accuracy"], "pooled_oof_balanced_accuracy": pooled["balanced_accuracy"],
            "pooled_oof_macro_f1": pooled["macro_f1"],
            "convergence_warning_folds": int(subset.convergence_warning.sum()),
            "mean_n_iter": subset.n_iter.mean(), "max_n_iter": subset.n_iter.max(),
            "total_fit_seconds": subset.fit_seconds.sum(), "total_vectorization_seconds": subset.vectorization_seconds.sum(),
            "mean_train_feature_dimensions": train_stats.feature_dimensions.mean(),
            "mean_train_nnz": train_stats.nnz.mean(), "mean_train_density": train_stats.density.mean()})

    # Include newly reproduced historical Phase 3 TF-IDF and frozen DeBERTa C=2 references.
    legacy_fold_df = pd.DataFrame(legacy_rows)
    summary_rows.append({"candidate": "phase3_tfidf_legacy_c4_reproduced", "source_type": "historical reproduced",
        "representation": "word_char_legacy_char", "C": 4.0,
        "mean_fold_accuracy": legacy_mean["accuracy"], "std_fold_accuracy_population": legacy_std["accuracy"],
        "mean_fold_balanced_accuracy": legacy_mean["balanced_accuracy"],
        "std_fold_balanced_accuracy_population": legacy_std["balanced_accuracy"],
        "mean_fold_macro_f1": legacy_mean["macro_f1"], "std_fold_macro_f1_population": legacy_std["macro_f1"],
        "pooled_oof_accuracy": legacy_pooled["accuracy"], "pooled_oof_balanced_accuracy": legacy_pooled["balanced_accuracy"],
        "pooled_oof_macro_f1": legacy_pooled["macro_f1"],
        "convergence_warning_folds": int(legacy_fold_df.convergence_warning.sum()),
        "mean_n_iter": legacy_fold_df.n_iter.mean(), "max_n_iter": legacy_fold_df.n_iter.max(),
        "total_fit_seconds": legacy_fold_df.fit_seconds.sum(),
        "total_vectorization_seconds": legacy_fold_df.vectorization_seconds.sum(),
        "mean_train_feature_dimensions": legacy_fold_df.n_features.mean(),
        "mean_train_nnz": legacy_fold_df.train_nnz.mean(), "mean_train_density": legacy_fold_df.train_density.mean(),
        "exact_historical_oof_match": legacy_reproduction["exact_oof_prediction_match"],
        "historical_prediction_differences": legacy_reproduction["prediction_differences"]})
    c2_reference = pd.read_csv(ROOT / "outputs/phase4_candidates/c_search/fixed_c_comparison.csv")
    c2_reference = c2_reference[c2_reference.C == 2.0].iloc[0]
    summary_rows.append({"candidate": "phase4_frozen_deberta_c2_reference", "source_type": "historical reference",
        "representation": "Frozen DeBERTa embedding", "C": 2.0,
        "mean_fold_accuracy": np.nan, "std_fold_accuracy_population": np.nan,
        "mean_fold_balanced_accuracy": c2_reference.fold_balanced_accuracy_mean,
        "std_fold_balanced_accuracy_population": c2_reference.fold_balanced_accuracy_std,
        "mean_fold_macro_f1": c2_reference.fold_macro_f1_mean,
        "std_fold_macro_f1_population": c2_reference.fold_macro_f1_std,
        "pooled_oof_accuracy": c2_reference.oof_accuracy,
        "pooled_oof_balanced_accuracy": c2_reference.oof_balanced_accuracy,
        "pooled_oof_macro_f1": c2_reference.oof_macro_f1,
        "convergence_warning_folds": c2_reference.convergence_warning_folds,
        "mean_n_iter": c2_reference.mean_n_iter, "max_n_iter": c2_reference.max_n_iter,
        "total_fit_seconds": c2_reference.total_fit_seconds,
        "total_vectorization_seconds": np.nan, "mean_train_feature_dimensions": 768,
        "mean_train_nnz": np.nan, "mean_train_density": np.nan})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT / "comparison_summary.csv", index=False)

    elapsed = time.perf_counter() - started
    runtime = {"python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "threadpoolctl": __import__("threadpoolctl").__version__,
        "fit_thread_limit": 1, "threadpools_outside_fit": threadpool_info(),
        "train_csv_sha256": sha256_file(train_path), "split_indices_sha256": sha256_file(split_path),
        "fold_assignments_sha256": sha256_file(assignments_path), "historical_oof_sha256": sha256_file(old_path),
        "historical_metrics_sha256": sha256_file(ROOT / "experiments/results/baseline_metrics.json"),
        "phase4_c2_reference_sha256": sha256_file(ROOT / "outputs/phase4_candidates/c_search/fixed_c_comparison.csv"),
        "sparse_precision": "float32 CSR; never densified", "test_csv_read": False,
        "hidden_test_labels_used": False, "gpu_used": False, "validation_fit_for_vectorizers": False,
        "legacy_oof_exact_match": legacy_reproduction["exact_oof_prediction_match"],
        "legacy_oof_mismatches": legacy_reproduction["prediction_differences"], "experiment_elapsed_seconds": elapsed}
    (OUT / "runtime_manifest.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    new = summary_df[summary_df.source_type == "new experiment"]
    best_ba = new.loc[new.pooled_oof_balanced_accuracy.idxmax()]
    best_f1 = new.loc[new.pooled_oof_macro_f1.idxmax()]
    best_word = new[new.representation == "word"].sort_values("pooled_oof_balanced_accuracy").iloc[-1]
    best_char = new[new.representation == "char_wb"].sort_values("pooled_oof_balanced_accuracy").iloc[-1]
    best_fusion = new[new.representation == "word_char_wb"].sort_values("pooled_oof_balanced_accuracy").iloc[-1]
    report = [
        "# Phase 5.1 - Word / Character TF-IDF Baselines", "",
        "## Summary", "",
        f"Original Phase 3 TF-IDF baseline reproduction: **{'exact OOF match' if legacy_reproduction['exact_oof_prediction_match'] else 'not exact'}**, with {legacy_reproduction['prediction_differences']} mismatches out of 2,699 rows.",
        f"Best new pooled OOF Balanced Accuracy: **{best_ba.candidate} = {best_ba.pooled_oof_balanced_accuracy:.4f}**.",
        f"Best new pooled OOF Macro F1: **{best_f1.candidate} = {best_f1.pooled_oof_macro_f1:.4f}**.",
        "The Frozen DeBERTa C=2 pooled OOF reference is 0.3760 Balanced Accuracy / 0.3717 Macro F1. The reported Kaggle 0.347 score is historical and was not used to tune this experiment.", "",
        "## Step 0: historical baseline", "",
        "Original Part D baseline: word TF-IDF (word, 1-2 grams, min_df=2, max_features=150,000, sublinear TF, Unicode accent stripping), plus `char` TF-IDF (3-5 grams, min_df=2, max_features=200,000), combined with sklearn `FeatureUnion`; float32; Logistic Regression C=4, max_iter=3000, class_weight balanced, lbfgs, seed 42. It is a historical configuration distinct from all six new settings. The existing saved OOF maps row-for-row to train.csv. The current whitespace cleaning function changes 0 source texts.",
        f"Historical saved pooled metrics: Accuracy {historical_metrics['accuracy']:.4f}, BA {historical_metrics['balanced_accuracy']:.4f}, Macro F1 {historical_metrics['f1_macro']:.4f}. Reproduction pooled metrics: Accuracy {legacy_pooled['accuracy']:.4f}, BA {legacy_pooled['balanced_accuracy']:.4f}, Macro F1 {legacy_pooled['macro_f1']:.4f}.",
        "Reproduction details: `phase3_tfidf_reproduction.json`; row-ordered OOF: `oof_predictions/phase3_tfidf_reproduced.csv`; mismatches: `oof_predictions/phase3_tfidf_reproduction_differences.csv`.", "",
        "## Protocol", "",
        "- Original five saved grouped folds; 2,699 rows, 150 prompt groups, 18 alphabetical classes.",
        "- New representations: word TF-IDF, `char_wb` TF-IDF, and sparse hstack of both with row-wise L2 normalization after concatenation.",
        "- For each representation, C=1 and C=2; all other classifier settings fixed at max_iter=5000, class_weight balanced, lbfgs, random_state=42.",
        "- Fit vocabulary and IDF on fold training text only. Validation text was transformed only. No matrices were densified.",
        "- Pooled OOF scores are distinct from unweighted mean-fold metrics; fold SD uses population standard deviation. Macro F1 uses all 18 fixed classes and zero_division=0.", "",
        "## Six new configurations", "",
        "| Configuration | Mean fold BA +/- SD | Pooled OOF BA | Mean fold Macro F1 +/- SD | Pooled OOF Macro F1 | warnings | mean n_iter | vectorize sec | fit sec | mean dimensions | mean train nnz | mean density |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in new.itertuples(index=False):
        report.append(f"| {row.candidate} | {row.mean_fold_balanced_accuracy:.4f} +/- {row.std_fold_balanced_accuracy_population:.4f} | {row.pooled_oof_balanced_accuracy:.4f} | {row.mean_fold_macro_f1:.4f} +/- {row.std_fold_macro_f1_population:.4f} | {row.pooled_oof_macro_f1:.4f} | {row.convergence_warning_folds}/5 | {row.mean_n_iter:.1f} | {row.total_vectorization_seconds:.2f} | {row.total_fit_seconds:.2f} | {row.mean_train_feature_dimensions:.0f} | {row.mean_train_nnz:.0f} | {row.mean_train_density:.6g} |")
    report += ["", "## Comparisons and interpretation", "",
        f"- Best word pooled OOF BA: {best_word.candidate} = {best_word.pooled_oof_balanced_accuracy:.4f}; best char_wb: {best_char.candidate} = {best_char.pooled_oof_balanced_accuracy:.4f}; best word+char_wb fusion: {best_fusion.candidate} = {best_fusion.pooled_oof_balanced_accuracy:.4f}.",
        "- Character versus word and fusion versus each branch must be interpreted at the same C using paired folds in `fold_metrics.csv`; rank alone does not establish stable improvement.",
        f"- Strongest new sparse BA/F1 are {best_ba.pooled_oof_balanced_accuracy:.4f}/{best_f1.pooled_oof_macro_f1:.4f}. Frozen DeBERTa C=2 reference is 0.3760/0.3717 pooled OOF. Sparse baselines {'approach or exceed' if best_ba.pooled_oof_balanced_accuracy >= 0.37597066865523243 else 'remain below'} the DeBERTa Balanced Accuracy point estimate.",
        "- Review class-specific errors and paired-fold deltas for the strongest sparse candidate before considering further modeling. Do not use public leaderboard scores as a tuning target.", "",
        "## Outputs", "",
        "`fold_metrics.csv` stores all 30 new fold fits; `feature_statistics.csv` stores train/validation sparse dimensions, nnz, density and vectorization times; six full OOF files are in `oof_predictions/`; runtime details are in `runtime_manifest.json`.", "",
        "## Limits and next experiment", "",
        "Five folds over 150 prompts have substantial sampling uncertainty; differences between close point estimates are not definitive. Phase 4.3 C=2 results are a historical grouped-CV reference, not a target. The public score 0.347 is owner-reported and separate from CV. No test.csv or hidden labels were read; no DeBERTa training or embedding extraction occurred; DeBERTa + TF-IDF fusion was not run.",
        "Next: analyze per-class and row-level errors of the best sparse OOF model against the Frozen DeBERTa C=2 OOF predictions on the same rows. Use those diagnostics to decide whether a small, pre-specified late-fusion experiment is warranted.", ""]
    (OUT / "PHASE5_1_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    LOGGER.info("Phase 5.1 complete: %.1f seconds; exact historical OOF=%s", elapsed, legacy_reproduction["exact_oof_prediction_match"])
    print(json.dumps({"output_dir": str(OUT), "legacy_oof_exact_match": legacy_reproduction["exact_oof_prediction_match"],
        "legacy_mismatches": legacy_reproduction["prediction_differences"],
        "best_pooled_ba": {"candidate": best_ba.candidate, "score": best_ba.pooled_oof_balanced_accuracy},
        "best_pooled_macro_f1": {"candidate": best_f1.candidate, "score": best_f1.pooled_oof_macro_f1},
        "elapsed_seconds": elapsed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
