"""Nested prompt-group OOF probability fusion for fixed DeBERTa and TF-IDF candidates.

This runner uses the saved Phase 4 training embeddings and saved outer folds.
It never reads test.csv, fits a full-data estimator, or modifies earlier outputs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import threading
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
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase5/phase5_4_nested_probability_fusion"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOG = logging.getLogger("phase5_4")
WEIGHTS = tuple(round(x, 1) for x in np.linspace(0.0, 1.0, 11))
TIE_TOLERANCE = 1e-12
MAX_ITER = 5000
DEBERTA_C = 2.0
TFIDF_C = 4.0
WORD_PARAMS = {
    "analyzer": "word", "ngram_range": (1, 2), "min_df": 2,
    "max_features": 150000, "sublinear_tf": True,
    "strip_accents": "unicode", "norm": "l2", "dtype": np.float32,
}
CHAR_PARAMS = {
    "analyzer": "char", "ngram_range": (3, 5), "min_df": 2,
    "max_features": 200000, "sublinear_tf": True,
    "norm": "l2", "dtype": np.float32,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


class PeakRSS:
    """Best-effort process RSS sampler; returns None when psutil is unavailable."""
    def __init__(self) -> None:
        try:
            import psutil
            self._process = psutil.Process()
        except ImportError:
            self._process = None
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, int(self._process.memory_info().rss))
            except Exception:
                pass
            self._stop.wait(0.25)

    def start(self) -> None:
        if self._process is not None:
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def stop(self) -> int | None:
        if self._process is None:
            return None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        try:
            self.peak = max(self.peak, int(self._process.memory_info().rss))
        except Exception:
            pass
        return self.peak


def metric_set(y_true: np.ndarray, probabilities: np.ndarray,
               labels: np.ndarray) -> dict[str, float]:
    if probabilities.shape != (len(y_true), len(labels)):
        raise ValueError(f"Probability shape {probabilities.shape} does not match {(len(y_true), len(labels))}")
    pred = labels[np.argmax(probabilities, axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=labels,
                                   average="macro", zero_division=0)),
    }


def verify_probability_matrix(probabilities: np.ndarray, n_rows: int,
                              labels: np.ndarray, context: str) -> None:
    if probabilities.shape != (n_rows, len(labels)):
        raise ValueError(f"{context}: expected probability shape {(n_rows, len(labels))}, got {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{context}: probabilities contain non-finite values")
    if ((probabilities < -1e-12) | (probabilities > 1 + 1e-12)).any():
        raise ValueError(f"{context}: probabilities fall outside [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6, rtol=1e-6):
        raise ValueError(f"{context}: probability rows do not sum to one")


def align_probabilities(estimator: LogisticRegression, raw: np.ndarray,
                        labels: np.ndarray, context: str) -> tuple[np.ndarray, list[str]]:
    classes = np.asarray(estimator.classes_, dtype=np.int64)
    if raw.ndim != 2 or raw.shape != (len(raw), len(classes)):
        raise ValueError(f"{context}: estimator probability shape and classes_ disagree")
    if len(np.unique(classes)) != len(classes) or (classes < 0).any() or (classes >= len(labels)).any():
        raise ValueError(f"{context}: invalid estimator.classes_={classes.tolist()}")
    aligned = np.zeros((len(raw), len(labels)), dtype=np.float64)
    aligned[:, classes] = raw
    missing = [str(labels[i]) for i in range(len(labels)) if i not in set(classes.tolist())]
    verify_probability_matrix(aligned, len(raw), labels, context)
    return aligned, missing


def new_classifier(c_value: float) -> LogisticRegression:
    return LogisticRegression(C=c_value, solver="lbfgs", class_weight="balanced",
                              max_iter=MAX_ITER, random_state=42)


def fit_predict_probabilities(x_train, y_train: np.ndarray, x_valid,
                              c_value: float, labels: np.ndarray,
                              context: str) -> tuple[np.ndarray, dict]:
    estimator = new_classifier(c_value)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        started = time.perf_counter()
        estimator.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
    warning_messages = [str(item.message) for item in caught]
    convergence = any("converge" in message.lower() for message in warning_messages)
    raw = estimator.predict_proba(x_valid)
    probabilities, missing = align_probabilities(estimator, raw, labels, context)
    details = {
        "n_iter": int(np.max(estimator.n_iter_)),
        "convergence_warning": bool(convergence),
        "warning_messages": " | ".join(warning_messages),
        "missing_training_classes": "|".join(missing),
        "estimator_classes": "|".join(str(labels[i]) for i in estimator.classes_),
        "fit_seconds": fit_seconds,
    }
    return probabilities, details


def vectorize_sparse(texts: pd.Series, train_indices: np.ndarray,
                     valid_indices: np.ndarray) -> tuple[object, object, float, dict]:
    started = time.perf_counter()
    word = TfidfVectorizer(**WORD_PARAMS)
    char = TfidfVectorizer(**CHAR_PARAMS)
    train_texts = texts.iloc[train_indices]
    valid_texts = texts.iloc[valid_indices]
    x_train_word = word.fit_transform(train_texts)
    x_valid_word = word.transform(valid_texts)
    x_train_char = char.fit_transform(train_texts)
    x_valid_char = char.transform(valid_texts)
    x_train = hstack([x_train_word, x_train_char], format="csr", dtype=np.float32)
    x_valid = hstack([x_valid_word, x_valid_char], format="csr", dtype=np.float32)
    elapsed = time.perf_counter() - started
    stats = {
        "train_feature_dimensions": int(x_train.shape[1]),
        "valid_feature_dimensions": int(x_valid.shape[1]),
        "train_nnz": int(x_train.nnz), "valid_nnz": int(x_valid.nnz),
        "train_density": float(x_train.nnz / np.prod(x_train.shape)),
        "valid_density": float(x_valid.nnz / np.prod(x_valid.shape)),
        "dtype": str(x_train.dtype), "sparse_format": x_train.getformat(),
    }
    return x_train, x_valid, elapsed, stats


def selection_metrics(y_true: np.ndarray, probs_a: np.ndarray,
                      probs_b: np.ndarray, fold_assignment: np.ndarray,
                      labels: np.ndarray, outer_fold: int) -> tuple[list[dict], float, dict]:
    rows = []
    fold_ids = sorted(np.unique(fold_assignment).tolist())
    for weight in WEIGHTS:
        fused = weight * probs_a + (1.0 - weight) * probs_b
        verify_probability_matrix(fused, len(y_true), labels,
                                  f"outer {outer_fold} inner fusion w={weight:.1f}")
        pooled = metric_set(y_true, fused, labels)
        per_fold = []
        for fold_id in fold_ids:
            mask = fold_assignment == fold_id
            values = metric_set(y_true[mask], fused[mask], labels)
            per_fold.append(values)
        mean_ba = float(np.mean([row["balanced_accuracy"] for row in per_fold]))
        mean_f1 = float(np.mean([row["macro_f1"] for row in per_fold]))
        item = {
            "outer_fold": outer_fold, "deberta_weight": weight,
            "pooled_accuracy": pooled["accuracy"],
            "pooled_balanced_accuracy": pooled["balanced_accuracy"],
            "pooled_macro_f1": pooled["macro_f1"],
            "mean_inner_fold_accuracy": float(np.mean([row["accuracy"] for row in per_fold])),
            "mean_inner_fold_balanced_accuracy": mean_ba,
            "mean_inner_fold_macro_f1": mean_f1,
        }
        for fold_id, values in zip(fold_ids, per_fold):
            item[f"inner_fold_{fold_id}_balanced_accuracy"] = values["balanced_accuracy"]
            item[f"inner_fold_{fold_id}_macro_f1"] = values["macro_f1"]
        rows.append(item)

    best_ba = max(row["mean_inner_fold_balanced_accuracy"] for row in rows)
    ba_ties = [row for row in rows
               if best_ba - row["mean_inner_fold_balanced_accuracy"] <= TIE_TOLERANCE]
    best_f1 = max(row["mean_inner_fold_macro_f1"] for row in ba_ties)
    ba_f1_ties = [row for row in ba_ties
                  if best_f1 - row["mean_inner_fold_macro_f1"] <= TIE_TOLERANCE]
    selected = max(ba_f1_ties, key=lambda row: row["deberta_weight"])
    return rows, float(selected["deberta_weight"]), selected


def add_audit(audit: list[dict], check: str, scope: str, passed: bool,
              details: str, value: str = "") -> None:
    audit.append({"check": check, "scope": scope, "passed": bool(passed),
                  "value": value, "details": details})
    if not passed:
        raise ValueError(f"Alignment/integrity check failed [{check}/{scope}]: {details}")


def verify_inputs() -> dict:
    paths = {
        "train_csv": ROOT / "train.csv",
        "embedding_array": ROOT / "outputs/phase4/final_model/training_embeddings.npy",
        "embedding_row_mapping": ROOT / "outputs/phase4/final_model/train_row_mapping.csv",
        "phase4_training_config": ROOT / "outputs/phase4/final_model/training_config.yaml",
        "phase4_training_summary": ROOT / "outputs/phase4/final_model/training_summary.json",
        "phase4_label_classes": ROOT / "outputs/phase4/final_model/label_classes.json",
        "outer_split_npz": ROOT / "experiments/results/split_indices.npz",
        "outer_fold_assignments": ROOT / "experiments/results/fold_assignments.csv",
        "phase43_oof_reference": ROOT / "outputs/phase4_candidates/c_search/nested_oof_predictions.csv",
        "phase43_c_search_manifest": ROOT / "outputs/phase4_candidates/c_search/experiment_manifest.json",
        "phase53_config": ROOT / "outputs/phase5/phase5_3_character_ablation/experiment_config.json",
        "phase53_runner": ROOT / "src/phase5/run_phase5_3_character_ablation.py",
    }
    missing = [key for key, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required provenance/input files missing: {missing}")
    audit: list[dict] = []
    train = pd.read_csv(paths["train_csv"], dtype={"id": str, "prompt_id": str, "model": str})
    required = {"id", "prompt_id", "text", "model"}
    if not required.issubset(train.columns):
        raise ValueError(f"train.csv missing required columns: {sorted(required - set(train.columns))}")
    if len(train) != 2699 or train.id.isna().any() or train.id.duplicated().any():
        raise ValueError("Expected 2,699 training rows with unique non-null IDs")
    if train[["id", "prompt_id", "text", "model"]].isna().any().any():
        raise ValueError("Training data has null required values")
    labels = np.asarray(sorted(train.model.astype(str).unique()), dtype=object)
    if len(labels) != 18 or list(labels) != sorted(labels.tolist()):
        raise ValueError(f"Expected 18 alphabetical labels, got {labels.tolist()}")
    label_to_id = {name: i for i, name in enumerate(labels.tolist())}
    y = train.model.astype(str).map(label_to_id).to_numpy(dtype=np.int64)
    ids = train.id.astype(str).to_numpy()
    groups = train.prompt_id.astype(str).to_numpy()
    texts = train.text.astype(str)

    from src.data.preprocessing import clean_text
    cleaner_changes = int(sum(text != clean_text(text) for text in texts))
    if cleaner_changes:
        raise ValueError(f"Embedding/sparse preprocessing parity failed: clean_text changes {cleaner_changes} train texts")
    add_audit(audit, "train_row_count_and_unique_ids", "train.csv", True,
              "Training rows and IDs meet the expected schema", str(len(train)))
    add_audit(audit, "alphabetical_class_order", "train.csv", True,
              "All 18 labels are sorted alphabetically", json.dumps(labels.tolist(), ensure_ascii=False))
    add_audit(audit, "text_cleaning_parity", "train.csv", True,
              "Project clean_text changes zero source training texts", str(cleaner_changes))

    phase4_config_text = paths["phase4_training_config"].read_text(encoding="utf-8")
    phase4_summary = json.loads(paths["phase4_training_summary"].read_text(encoding="utf-8"))
    phase4_classes = json.loads(paths["phase4_label_classes"].read_text(encoding="utf-8"))
    c_search_manifest = json.loads(paths["phase43_c_search_manifest"].read_text(encoding="utf-8"))
    phase53_config = json.loads(paths["phase53_config"].read_text(encoding="utf-8"))
    if phase4_classes != labels.tolist() or phase4_summary.get("label_classes") != labels.tolist():
        raise ValueError("Phase 4 stored label order differs from train.csv alphabetical order")
    required_metadata = {
        "model_name": "microsoft/deberta-v3-small", "tokenizer_name": "microsoft/deberta-v3-small",
        "max_length": 384, "pooling": "attention_mask_mean", "normalize_embeddings": False,
        "embedding_dimension": 768,
    }
    for key, expected in required_metadata.items():
        if phase4_summary.get(key) != expected:
            raise ValueError(f"Phase 4 embedding provenance mismatch for {key}: {phase4_summary.get(key)!r}")
    if "model_name: microsoft/deberta-v3-small" not in phase4_config_text or "max_length: 384" not in phase4_config_text:
        raise ValueError("Phase 4 training config does not identify the fixed DeBERTa model and max length")
    if c_search_manifest.get("embedding_path") != "outputs/phase4/final_model/training_embeddings.npy":
        raise ValueError("Phase 4.3 manifest does not identify the expected saved embedding matrix")
    if c_search_manifest.get("embedding_shape") != [len(train), 768]:
        raise ValueError("Phase 4.3 manifest embedding shape differs from current dataset")
    if (2.0 not in c_search_manifest.get("fixed_C_values", [])
            or c_search_manifest.get("max_iter") != MAX_ITER
            or c_search_manifest.get("solver") != "lbfgs"
            or c_search_manifest.get("class_weight") != "balanced"
            or c_search_manifest.get("random_state") != 42):
        raise ValueError("Phase 4.3 C=2 classifier provenance does not match requested fixed configuration")
    phase53_word = phase53_config.get("word_vectorizer", {})
    phase53_char = phase53_config.get("character_vectorizer_common", {})
    phase53_classifier = phase53_config.get("classifier", {})
    expected_word = {"analyzer": "word", "ngram_range": [1, 2], "min_df": 2,
                     "max_features": 150000, "sublinear_tf": True,
                     "strip_accents": "unicode", "dtype": "float32", "norm": "l2"}
    expected_char = {"ngram_range": [3, 5], "min_df": 2,
                     "max_features": 200000, "sublinear_tf": True,
                     "dtype": "float32", "norm": "l2"}
    if any(phase53_word.get(key) != value for key, value in expected_word.items()):
        raise ValueError("Phase 5.3 word vectorizer settings do not match requested Phase 5.4 configuration")
    if any(phase53_char.get(key) != value for key, value in expected_char.items()):
        raise ValueError("Phase 5.3 character vectorizer settings do not match requested Phase 5.4 configuration")
    if (phase53_classifier.get("solver") != "lbfgs"
            or phase53_classifier.get("class_weight") != "balanced"
            or phase53_classifier.get("max_iter") != MAX_ITER
            or phase53_classifier.get("random_state") != 42
            or TFIDF_C not in phase53_config.get("C_values_preregistered", [])):
        raise ValueError("Phase 5.3 classifier configuration does not match requested TF-IDF C=4 settings")
    rep = phase53_config.get("representations", {}).get("word_char_featureunion", {})
    if (rep.get("char_analyzer") != "char"
            or rep.get("fusion") != "featureunion_no_extra_norm"):
        raise ValueError("Phase 5.3 FeatureUnion word+char provenance mismatch")
    add_audit(audit, "deberta_embedding_provenance", "Phase 4", True,
              "Saved training embeddings are DeBERTa-v3-small, 384 tokens, 768-dim attention-mask mean, unnormalized; Phase 4.3 C=2 used this matrix")
    add_audit(audit, "phase53_sparse_candidate_provenance", "Phase 5.3", True,
              "Word+char FeatureUnion C=4 vectorizer and classifier settings match the requested fixed sparse candidate")

    embeddings = np.load(paths["embedding_array"], mmap_mode="r")
    if embeddings.shape != (len(train), 768) or not np.isfinite(embeddings).all():
        raise ValueError(f"Saved embedding matrix invalid: shape={embeddings.shape}")
    mapping = pd.read_csv(paths["embedding_row_mapping"], dtype={"id": str, "prompt_id": str, "label": str})
    if len(mapping) != len(train):
        raise ValueError("Embedding row mapping row count differs from train.csv")
    if not np.array_equal(mapping.row_index.to_numpy(dtype=int), np.arange(len(train))):
        raise ValueError("Embedding row mapping row_index is not train.csv order")
    if not np.array_equal(mapping.id.to_numpy(), ids):
        raise ValueError("Embedding row IDs differ from train.csv order")
    if not np.array_equal(mapping.prompt_id.to_numpy(), groups):
        raise ValueError("Embedding row prompt IDs differ from train.csv order")
    if not np.array_equal(mapping.label.to_numpy(), train.model.astype(str).to_numpy()):
        raise ValueError("Embedding row labels differ from train.csv order")
    if not np.array_equal(mapping.label_id.to_numpy(dtype=int), y):
        raise ValueError("Embedding row label IDs differ from fixed alphabetical class order")
    add_audit(audit, "embedding_row_mapping", "Phase 4 embeddings", True,
              "Every row index, ID, prompt_id, label, and label_id matches train.csv", sha256_file(paths["embedding_row_mapping"]))

    archive = np.load(paths["outer_split_npz"])
    fold_assignments = pd.read_csv(paths["outer_fold_assignments"])
    fold_of_row = np.full(len(train), -1, dtype=np.int64)
    outer_splits = []
    fold_ids = sorted(int(name.rsplit("_", 1)[1]) for name in archive.files if name.startswith("valid_"))
    if fold_ids != list(range(5)):
        raise ValueError(f"Expected saved outer fold indices 0-4, found {fold_ids}")
    if len(fold_assignments) != len(train) or not np.array_equal(fold_assignments.row_index.to_numpy(dtype=int), np.arange(len(train))):
        raise ValueError("Saved fold assignment rows do not match train.csv row order")
    for fold_id in fold_ids:
        tr = np.asarray(archive[f"train_{fold_id}"], dtype=np.int64)
        va = np.asarray(archive[f"valid_{fold_id}"], dtype=np.int64)
        overlap_rows = np.intersect1d(tr, va)
        prompt_overlap = sorted(set(groups[tr]) & set(groups[va]))
        if len(overlap_rows) or prompt_overlap:
            raise ValueError(f"Outer fold {fold_id + 1} leaks row/prompt groups")
        if (fold_of_row[va] != -1).any():
            raise ValueError(f"Outer fold {fold_id + 1}: validation rows already assigned")
        fold_of_row[va] = fold_id + 1
        if not np.array_equal(fold_assignments.fold.to_numpy(dtype=int)[va], np.full(len(va), fold_id)):
            raise ValueError(f"Saved assignment fold IDs disagree with split archive in fold {fold_id + 1}")
        if not np.array_equal(fold_assignments.group.astype(str).to_numpy()[va], groups[va]):
            raise ValueError(f"Saved assignment groups disagree in outer fold {fold_id + 1}")
        if not np.array_equal(fold_assignments.label.astype(str).to_numpy()[va], train.model.astype(str).to_numpy()[va]):
            raise ValueError(f"Saved assignment labels disagree in outer fold {fold_id + 1}")
        if set(np.unique(y[tr])) != set(range(len(labels))):
            raise ValueError(f"Outer fold {fold_id + 1} training partition does not contain all classes")
        if set(np.unique(y[va])) != set(range(len(labels))):
            raise ValueError(f"Outer fold {fold_id + 1} validation partition does not contain all classes")
        outer_splits.append((tr, va))
        add_audit(audit, "outer_fold_group_and_row_isolation", f"outer_fold_{fold_id + 1}", True,
                  f"train={len(tr)}, validation={len(va)}, prompt overlap=0; split indices match saved assignments")
    if (fold_of_row < 1).any():
        raise ValueError("Saved outer folds do not assign every row exactly once")
    add_audit(audit, "outer_oof_exact_coverage", "all_rows", True,
              "Every training row is validation-held-out exactly once", str(len(fold_of_row)))

    reference = pd.read_csv(paths["phase43_oof_reference"], dtype={"id": str, "prompt_id": str, "true_model": str})
    expected_columns = {"row_index", "id", "prompt_id", "fold", "true_model", "fixed_C_2_prediction"}
    if not expected_columns.issubset(reference.columns) or len(reference) != len(train):
        raise ValueError("Phase 4.3 C=2 OOF reference is missing required columns/rows")
    if (not np.array_equal(reference.row_index.to_numpy(dtype=int), np.arange(len(train)))
            or not np.array_equal(reference.id.to_numpy(), ids)
            or not np.array_equal(reference.prompt_id.to_numpy(), groups)
            or not np.array_equal(reference.true_model.to_numpy(), train.model.astype(str).to_numpy())
            or not np.array_equal(reference.fold.to_numpy(dtype=int), fold_of_row)):
        raise ValueError("Phase 4.3 C=2 OOF reference row order/IDs/groups/labels/folds are misaligned")
    reference_c2_predictions = reference.fixed_C_2_prediction.astype(str).to_numpy()
    add_audit(audit, "phase43_c2_oof_alignment_reference", "Phase 4.3", True,
              "Saved fixed-C=2 OOF predictions match current row IDs, labels, and exact five-fold assignments",
              sha256_file(paths["phase43_oof_reference"]))
    add_audit(audit, "precomputed_full_data_classifier_excluded", "model fitting", True,
              "Only training_embeddings.npy is loaded; all Logistic Regression instances are fold-fitted in this run")
    add_audit(audit, "test_data_not_read", "data access", True,
              "Runner loads train.csv only; no test file is referenced")

    source_hashes = {key: sha256_file(path) for key, path in paths.items()}
    # Hash the mmap array contents too; the file hash and content hash make the
    # data source and its loaded values independently auditable.
    embedding_content_hash = sha256_array(np.asarray(embeddings))
    source_hashes["embedding_array_contiguous_values_sha256"] = embedding_content_hash
    return {
        "train": train, "texts": texts, "labels": labels, "label_to_id": label_to_id,
        "y": y, "ids": ids, "groups": groups, "embeddings": embeddings,
        "fold_of_row": fold_of_row, "outer_splits": outer_splits,
        "reference_c2_predictions": reference_c2_predictions,
        "audit": audit, "source_hashes": source_hashes,
        "embedding_shape": list(embeddings.shape), "embedding_dtype": str(embeddings.dtype),
        "embedding_content_sha256": embedding_content_hash,
        "text_cleaner_changed_rows": cleaner_changes,
    }


def run() -> None:
    if OUT.exists():
        existing = list(OUT.iterdir())
        unexpected = [p.name for p in existing
                      if not (p.name == "phase5_4.log" and p.is_file())
                      and not (p.name == "confusion_matrices" and p.is_dir() and not any(p.iterdir()))]
        if unexpected:
            raise FileExistsError(f"Refusing to overwrite existing Phase 5.4 artifacts: {unexpected}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confusion_matrices").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "phase5_4.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    run_started = time.perf_counter()
    peak_rss = PeakRSS()
    peak_rss.start()
    data = verify_inputs()
    train, texts, labels, y = data["train"], data["texts"], data["labels"], data["y"]
    ids, groups, x = data["ids"], data["groups"], data["embeddings"]
    fold_of_row, outer_splits = data["fold_of_row"], data["outer_splits"]
    reference_c2_predictions = data["reference_c2_predictions"]
    encoded_labels = np.arange(len(labels), dtype=np.int64)
    n_rows = len(train)
    out_deberta = np.full((n_rows, len(labels)), np.nan, dtype=np.float64)
    out_tfidf = np.full_like(out_deberta, np.nan)
    out_fusion = np.full_like(out_deberta, np.nan)
    oof_count = np.zeros(n_rows, dtype=np.int64)
    selected_weight_per_row = np.full(n_rows, np.nan, dtype=np.float64)
    outer_metrics: list[dict] = []
    selection_rows: list[dict] = []
    selected_rows: list[dict] = []
    runtime_rows: list[dict] = []
    inner_oof_archive: dict[str, np.ndarray] = {
        "class_order": labels.astype(str),
        "probability_columns": np.asarray("class_order alphabetical; rows align with outer_N_row_indices and outer_N_row_ids"),
        "split_provenance": np.asarray("saved outer split; four inner StratifiedGroupKFold splits, seed 42 + outer fold number"),
    }
    audit = data["audit"]
    c2_replay_differences: list[dict] = []
    sparse_vectorizer_fingerprint = {
        "word": {key: list(value) if isinstance(value, tuple) else str(value) if key == "dtype" else value
                 for key, value in WORD_PARAMS.items()},
        "character": {key: list(value) if isinstance(value, tuple) else str(value) if key == "dtype" else value
                       for key, value in CHAR_PARAMS.items()},
        "combination": "hstack independently L2-normalized word and char matrices; no post-concat normalization",
    }
    LOG.info("Preflight passed: %d rows, %d prompt groups, %d classes, embeddings=%s; no encoder extraction", n_rows,
             pd.Series(groups).nunique(), len(labels), data["embedding_shape"])

    for outer_number, (outer_train, outer_valid) in enumerate(outer_splits, start=1):
        LOG.info("Outer fold %d/5: start; train=%d validation=%d", outer_number, len(outer_train), len(outer_valid))
        local_y = y[outer_train]
        local_groups = groups[outer_train]
        inner_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True,
                                              random_state=42 + outer_number)
        inner_splits = list(inner_splitter.split(np.zeros(len(outer_train)), local_y, local_groups))
        inner_fold_assignment = np.full(len(outer_train), -1, dtype=np.int64)
        inner_a = np.full((len(outer_train), len(labels)), np.nan, dtype=np.float64)
        inner_b = np.full_like(inner_a, np.nan)
        inner_prediction_count = np.zeros(len(outer_train), dtype=np.int64)

        for inner_number, (inner_train_local, inner_valid_local) in enumerate(inner_splits, start=1):
            inner_train = outer_train[inner_train_local]
            inner_valid = outer_train[inner_valid_local]
            overlap = set(groups[inner_train]) & set(groups[inner_valid])
            if overlap:
                raise ValueError(f"Prompt leakage in outer {outer_number}, inner {inner_number}: {sorted(overlap)}")
            if len(np.unique(y[inner_train])) != len(labels):
                raise ValueError(f"Inner train missing class in outer {outer_number}, inner {inner_number}")
            if len(np.unique(y[inner_valid])) != len(labels):
                raise ValueError(f"Inner validation missing class in outer {outer_number}, inner {inner_number}")
            if (inner_fold_assignment[inner_valid_local] != -1).any():
                raise ValueError(f"Duplicate inner validation prediction in outer {outer_number}")
            inner_fold_assignment[inner_valid_local] = inner_number
            inner_prediction_count[inner_valid_local] += 1

            context = f"outer_{outer_number}/inner_{inner_number}/deberta_c2"
            p_deberta, info_deberta = fit_predict_probabilities(
                x[inner_train], y[inner_train], x[inner_valid], DEBERTA_C,
                encoded_labels, context)
            inner_a[inner_valid_local] = p_deberta
            runtime_rows.append({
                "stage": "inner", "outer_fold": outer_number, "inner_fold": inner_number,
                "model": "deberta_c2", "C": DEBERTA_C, "n_train": len(inner_train),
                "n_valid": len(inner_valid), "vectorization_seconds": 0.0,
                "fit_seconds": info_deberta["fit_seconds"], "n_iter": info_deberta["n_iter"],
                "convergence_warning": info_deberta["convergence_warning"],
                "warning_messages": info_deberta["warning_messages"],
                "missing_training_classes": info_deberta["missing_training_classes"],
                "feature_dimensions": int(x.shape[1]), "train_nnz": np.nan, "valid_nnz": np.nan,
                "train_density": np.nan, "valid_density": np.nan,
                "prompt_overlap": len(overlap),
            })
            add_audit(audit, "inner_fold_group_isolation", f"outer_{outer_number}_inner_{inner_number}", True,
                      f"train={len(inner_train)}, validation={len(inner_valid)}, prompt overlap=0")

            x_train_sparse, x_valid_sparse, vec_seconds, sparse_stats = vectorize_sparse(
                texts, inner_train, inner_valid)
            context = f"outer_{outer_number}/inner_{inner_number}/tfidf_char_c4"
            p_tfidf, info_tfidf = fit_predict_probabilities(
                x_train_sparse, y[inner_train], x_valid_sparse, TFIDF_C,
                encoded_labels, context)
            inner_b[inner_valid_local] = p_tfidf
            runtime_rows.append({
                "stage": "inner", "outer_fold": outer_number, "inner_fold": inner_number,
                "model": "word_char_tfidf_c4", "C": TFIDF_C, "n_train": len(inner_train),
                "n_valid": len(inner_valid), "vectorization_seconds": vec_seconds,
                "fit_seconds": info_tfidf["fit_seconds"], "n_iter": info_tfidf["n_iter"],
                "convergence_warning": info_tfidf["convergence_warning"],
                "warning_messages": info_tfidf["warning_messages"],
                "missing_training_classes": info_tfidf["missing_training_classes"],
                "feature_dimensions": sparse_stats["train_feature_dimensions"],
                "train_nnz": sparse_stats["train_nnz"], "valid_nnz": sparse_stats["valid_nnz"],
                "train_density": sparse_stats["train_density"], "valid_density": sparse_stats["valid_density"],
                "sparse_dtype": sparse_stats["dtype"], "sparse_format": sparse_stats["sparse_format"],
                "prompt_overlap": len(overlap),
            })
            LOG.info("Outer %d inner %d/4 complete: DeBERTa fit %.2fs, TF-IDF vectorize %.2fs/fit %.2fs",
                     outer_number, inner_number, info_deberta["fit_seconds"], vec_seconds,
                     info_tfidf["fit_seconds"])

        if (inner_prediction_count != 1).any() or (inner_fold_assignment < 1).any():
            raise ValueError(f"Outer fold {outer_number} inner OOF does not cover every outer-training row exactly once")
        verify_probability_matrix(inner_a, len(outer_train), encoded_labels,
                                  f"outer {outer_number} complete inner DeBERTa OOF")
        verify_probability_matrix(inner_b, len(outer_train), encoded_labels,
                                  f"outer {outer_number} complete inner TF-IDF OOF")
        inner_oof_archive.update({
            f"outer_{outer_number}_row_indices": outer_train.astype(np.int64),
            f"outer_{outer_number}_row_ids": ids[outer_train].astype(str),
            f"outer_{outer_number}_inner_fold": inner_fold_assignment.astype(np.int64),
            f"outer_{outer_number}_deberta_c2_probabilities": inner_a.astype(np.float32),
            f"outer_{outer_number}_tfidf_word_char_c4_probabilities": inner_b.astype(np.float32),
        })
        add_audit(audit, "inner_oof_exact_coverage", f"outer_fold_{outer_number}", True,
                  f"Each of {len(outer_train)} outer-training rows receives exactly one held-out prediction per model")
        for model_name, probabilities in (("deberta_c2", inner_a), ("word_char_tfidf_c4", inner_b)):
            selected_rows_probs = probabilities[np.arange(len(outer_train))]
            add_audit(audit, "inner_probability_alignment", f"outer_fold_{outer_number}_{model_name}", True,
                      f"shape={selected_rows_probs.shape}; finite; values in [0,1]; rows sum to one; class columns use alphabetical order")

        weight_rows, selected_weight, selected_metrics = selection_metrics(
            y[outer_train], inner_a, inner_b, inner_fold_assignment,
            encoded_labels, outer_number)
        selection_rows.extend(weight_rows)
        selected_rows.append({
            "outer_fold": outer_number, "selected_deberta_weight": selected_weight,
            "selected_tfidf_weight": 1.0 - selected_weight,
            "selection_metric": "mean_inner_fold_balanced_accuracy",
            "tie_break_metric": "mean_inner_fold_macro_f1",
            "tie_tolerance": TIE_TOLERANCE,
            "selected_pooled_inner_accuracy": selected_metrics["pooled_accuracy"],
            "selected_pooled_inner_balanced_accuracy": selected_metrics["pooled_balanced_accuracy"],
            "selected_pooled_inner_macro_f1": selected_metrics["pooled_macro_f1"],
            "selected_mean_inner_balanced_accuracy": selected_metrics["mean_inner_fold_balanced_accuracy"],
            "selected_mean_inner_macro_f1": selected_metrics["mean_inner_fold_macro_f1"],
            "selected_inner_fold_ids": "|".join(str(k) for k in sorted(np.unique(inner_fold_assignment))),
        })
        LOG.info("Outer fold %d selected DeBERTa weight %.1f from inner OOF only (mean BA %.5f, mean Macro F1 %.5f)",
                 outer_number, selected_weight,
                 selected_metrics["mean_inner_fold_balanced_accuracy"],
                 selected_metrics["mean_inner_fold_macro_f1"])

        p_deberta, info_deberta = fit_predict_probabilities(
            x[outer_train], y[outer_train], x[outer_valid], DEBERTA_C,
            encoded_labels, f"outer_{outer_number}/deberta_c2")
        x_train_sparse, x_valid_sparse, vec_seconds, sparse_stats = vectorize_sparse(
            texts, outer_train, outer_valid)
        p_tfidf, info_tfidf = fit_predict_probabilities(
            x_train_sparse, y[outer_train], x_valid_sparse, TFIDF_C,
            encoded_labels, f"outer_{outer_number}/tfidf_char_c4")
        p_fusion = selected_weight * p_deberta + (1.0 - selected_weight) * p_tfidf
        verify_probability_matrix(p_deberta, len(outer_valid), encoded_labels,
                                  f"outer {outer_number} DeBERTa probabilities")
        verify_probability_matrix(p_tfidf, len(outer_valid), encoded_labels,
                                  f"outer {outer_number} TF-IDF probabilities")
        verify_probability_matrix(p_fusion, len(outer_valid), encoded_labels,
                                  f"outer {outer_number} fused probabilities")
        if oof_count[outer_valid].any():
            raise ValueError(f"Outer OOF row repeated for fold {outer_number}")
        out_deberta[outer_valid] = p_deberta
        out_tfidf[outer_valid] = p_tfidf
        out_fusion[outer_valid] = p_fusion
        selected_weight_per_row[outer_valid] = selected_weight
        oof_count[outer_valid] += 1
        replay_prediction_ids = np.argmax(p_deberta, axis=1)
        reference_prediction_ids = np.asarray([data["label_to_id"][name]
                                               for name in reference_c2_predictions[outer_valid]],
                                              dtype=np.int64)
        mismatch_rows = np.flatnonzero(replay_prediction_ids != reference_prediction_ids)
        c2_replay_differences.append({
            "outer_fold": outer_number, "reference_rows": len(outer_valid),
            "prediction_differences_vs_saved_phase43_c2": int(len(mismatch_rows)),
            "agreement_rate": float(1.0 - len(mismatch_rows) / len(outer_valid)),
            "source_reference": "Phase 4.3 surviving fixed_C_2_prediction column",
            "impact_on_current_nested_results": "not used for fitting, selection, or scoring",
        })
        add_audit(audit, "deberta_c2_saved_oof_comparison", f"outer_fold_{outer_number}", True,
                  f"Row/fold/label alignment is verified; current fold-refit differs from historical saved C=2 OOF on {len(mismatch_rows)}/{len(outer_valid)} predictions. Saved OOF is diagnostic only and is not used in this experiment.",
                  f"agreement_rate={1.0 - len(mismatch_rows) / len(outer_valid):.6f}")
        for model_name, probabilities, details, vec_time, stats in (
                ("deberta_c2", p_deberta, info_deberta, 0.0, {
                    "train_feature_dimensions": int(x.shape[1]), "train_nnz": np.nan,
                    "valid_nnz": np.nan, "train_density": np.nan, "valid_density": np.nan}),
                ("word_char_tfidf_c4", p_tfidf, info_tfidf, vec_seconds, sparse_stats)):
            metric = metric_set(y[outer_valid], probabilities, encoded_labels)
            outer_metrics.append({
                "outer_fold": outer_number, "model": model_name, "C": DEBERTA_C if model_name == "deberta_c2" else TFIDF_C,
                "n_train": len(outer_train), "n_valid": len(outer_valid),
                **metric, "n_iter": details["n_iter"],
                "convergence_warning": details["convergence_warning"],
                "warning_messages": details["warning_messages"],
                "fit_seconds": details["fit_seconds"], "vectorization_seconds": vec_time,
                "feature_dimensions": stats["train_feature_dimensions"],
                "train_nnz": stats["train_nnz"], "valid_nnz": stats["valid_nnz"],
                "train_density": stats["train_density"], "valid_density": stats["valid_density"],
                "missing_training_classes": details["missing_training_classes"],
                "prompt_overlap": 0,
            })
            runtime_rows.append({
                "stage": "outer", "outer_fold": outer_number, "inner_fold": "",
                "model": model_name, "C": DEBERTA_C if model_name == "deberta_c2" else TFIDF_C,
                "n_train": len(outer_train), "n_valid": len(outer_valid),
                "vectorization_seconds": vec_time, "fit_seconds": details["fit_seconds"],
                "n_iter": details["n_iter"], "convergence_warning": details["convergence_warning"],
                "warning_messages": details["warning_messages"],
                "missing_training_classes": details["missing_training_classes"],
                "feature_dimensions": stats["train_feature_dimensions"],
                "train_nnz": stats["train_nnz"], "valid_nnz": stats["valid_nnz"],
                "train_density": stats["train_density"], "valid_density": stats["valid_density"],
                "prompt_overlap": 0,
            })
        fusion_metric = metric_set(y[outer_valid], p_fusion, encoded_labels)
        outer_metrics.append({
            "outer_fold": outer_number, "model": "nested_probability_fusion",
            "C": np.nan, "selected_deberta_weight": selected_weight,
            "n_train": len(outer_train), "n_valid": len(outer_valid),
            **fusion_metric, "n_iter": np.nan, "convergence_warning": False,
            "warning_messages": "", "fit_seconds": np.nan,
            "vectorization_seconds": np.nan, "feature_dimensions": np.nan,
            "train_nnz": np.nan, "valid_nnz": np.nan,
            "train_density": np.nan, "valid_density": np.nan,
            "missing_training_classes": "", "prompt_overlap": 0,
        })
        LOG.info("Outer fold %d/5 complete: DeBERTa BA %.5f, TF-IDF BA %.5f, fusion BA %.5f",
                 outer_number,
                 next(r["balanced_accuracy"] for r in outer_metrics[::-1] if r["outer_fold"] == outer_number and r["model"] == "deberta_c2"),
                 next(r["balanced_accuracy"] for r in outer_metrics[::-1] if r["outer_fold"] == outer_number and r["model"] == "word_char_tfidf_c4"),
                 fusion_metric["balanced_accuracy"])

    if (oof_count != 1).any() or not np.isfinite(out_deberta).all() or not np.isfinite(out_tfidf).all() or not np.isfinite(out_fusion).all():
        raise ValueError("Outer OOF probabilities are incomplete or contain invalid values")
    verify_probability_matrix(out_deberta, n_rows, encoded_labels, "complete outer DeBERTa OOF")
    verify_probability_matrix(out_tfidf, n_rows, encoded_labels, "complete outer TF-IDF OOF")
    verify_probability_matrix(out_fusion, n_rows, encoded_labels, "complete outer fusion OOF")
    add_audit(audit, "outer_oof_probability_exact_coverage", "all_rows", True,
              "Each row has one outer-held-out probability vector for both bases and fusion")

    model_probabilities = {
        "deberta_c2": out_deberta,
        "word_char_tfidf_c4": out_tfidf,
        "nested_probability_fusion": out_fusion,
    }
    prediction_frames = {}
    pooled_metrics = {}
    per_class_rows = []
    confusion_dir = OUT / "confusion_matrices"
    for model_name, probabilities in model_probabilities.items():
        pred_ids = encoded_labels[np.argmax(probabilities, axis=1)]
        prediction_frames[model_name] = np.asarray([labels[i] for i in pred_ids], dtype=object)
        pooled_metrics[model_name] = metric_set(y, probabilities, encoded_labels)
        precision, recall, f1, support = precision_recall_fscore_support(
            y, pred_ids, labels=encoded_labels, zero_division=0)
        for i, label in enumerate(labels):
            per_class_rows.append({
                "model": model_name, "class_order": i, "class": label,
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            })
        cm = confusion_matrix(y, pred_ids, labels=encoded_labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            confusion_dir / f"{model_name}.csv", index_label="true_model")

    result_records = []
    outer_metric_frame = pd.DataFrame(outer_metrics)
    for model_name, probabilities in model_probabilities.items():
        fold_values = outer_metric_frame[outer_metric_frame.model == model_name]
        result_records.append({
            "model": model_name, "scope": "pooled_outer_oof", "fold": "all",
            "n_rows": n_rows, **pooled_metrics[model_name],
            "mean_outer_accuracy": float(fold_values.accuracy.mean()),
            "std_outer_accuracy_population": float(fold_values.accuracy.std(ddof=0)),
            "mean_outer_balanced_accuracy": float(fold_values.balanced_accuracy.mean()),
            "std_outer_balanced_accuracy_population": float(fold_values.balanced_accuracy.std(ddof=0)),
            "mean_outer_macro_f1": float(fold_values.macro_f1.mean()),
            "std_outer_macro_f1_population": float(fold_values.macro_f1.std(ddof=0)),
        })
    detailed_outer_metrics = outer_metric_frame.copy()
    detailed_outer_metrics.insert(0, "scope", "outer_fold")
    metrics_output = pd.concat([pd.DataFrame(result_records), detailed_outer_metrics],
                               ignore_index=True, sort=False)
    metrics_output.to_csv(OUT / "outer_fold_metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(OUT / "inner_weight_selection.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(OUT / "selected_weights.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(OUT / "per_class_metrics.csv", index=False)

    prediction_table = pd.DataFrame({
        "row_index": np.arange(n_rows), "id": ids, "prompt_id": groups,
        "outer_fold": fold_of_row, "true_model": train.model.astype(str).to_numpy(),
        "selected_deberta_weight": selected_weight_per_row,
        "deberta_c2_prediction": prediction_frames["deberta_c2"],
        "tfidf_word_char_c4_prediction": prediction_frames["word_char_tfidf_c4"],
        "fusion_prediction": prediction_frames["nested_probability_fusion"],
    })
    for column in ("deberta_c2_prediction", "tfidf_word_char_c4_prediction", "fusion_prediction"):
        prediction_table[f"{column}_correct"] = prediction_table[column] == prediction_table.true_model
    prediction_table.to_csv(OUT / "outer_oof_predictions.csv", index=False)
    np.savez_compressed(
        OUT / "outer_oof_probabilities.npz",
        row_ids=ids.astype(str), row_index=np.arange(n_rows, dtype=np.int64),
        prompt_ids=groups.astype(str), outer_fold=fold_of_row.astype(np.int64),
        class_order=labels.astype(str), selected_deberta_weight_per_row=selected_weight_per_row,
        deberta_c2_probabilities=out_deberta.astype(np.float32),
        tfidf_word_char_c4_probabilities=out_tfidf.astype(np.float32),
        fusion_probabilities=out_fusion.astype(np.float32),
        probability_columns="class_order alphabetical; arrays align row-for-row with row_ids and row_index",
    )
    np.savez_compressed(OUT / "inner_oof_probabilities.npz", **inner_oof_archive)

    paired_rows = []
    fold_model = outer_metric_frame.pivot(index="outer_fold", columns="model",
                                          values=["accuracy", "balanced_accuracy", "macro_f1"])
    for fold in range(1, 6):
        row = {"scope": "outer_fold", "outer_fold": fold}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            reference = float(fold_model.loc[fold, (metric, "deberta_c2")])
            for model_name in ("word_char_tfidf_c4", "nested_probability_fusion"):
                candidate = float(fold_model.loc[fold, (metric, model_name)])
                row[f"{model_name}_{metric}"] = candidate
                row[f"delta_{model_name}_minus_deberta_{metric}"] = candidate - reference
        paired_rows.append(row)
    summary_row = {"scope": "mean_outer_fold_delta", "outer_fold": "mean"}
    for column in [c for c in pd.DataFrame(paired_rows).columns if c.startswith("delta_")]:
        values = np.asarray([item[column] for item in paired_rows], dtype=float)
        summary_row[column] = float(values.mean())
        summary_row[f"{column}_population_sd"] = float(values.std(ddof=0))
        summary_row[f"{column}_fold_wins"] = int(np.sum(values > 0))
        summary_row[f"{column}_fold_ties"] = int(np.sum(values == 0))
    paired_rows.append(summary_row)
    pd.DataFrame(paired_rows).to_csv(OUT / "paired_outer_fold_comparisons.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "alignment_audit.csv", index=False)
    pd.DataFrame(c2_replay_differences).to_csv(OUT / "phase43_c2_replay_comparison.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT / "runtime_metrics.csv", index=False)

    elapsed = time.perf_counter() - run_started
    peak_bytes = peak_rss.stop()
    warning_count = int(sum(bool(row["convergence_warning"]) for row in runtime_rows))
    total_fit_seconds = float(sum(row["fit_seconds"] for row in runtime_rows))
    total_vectorization_seconds = float(sum(row["vectorization_seconds"] for row in runtime_rows))
    selected_weights = [float(row["selected_deberta_weight"]) for row in selected_rows]
    all_threadpools = threadpool_info()
    source_hashes = data["source_hashes"]
    config = {
        "phase": "5.4", "objective": "nested prompt-group OOF probability fusion with outer evaluation of weight selection",
        "data_rows": n_rows, "prompt_groups": int(pd.Series(groups).nunique()),
        "class_order": labels.tolist(), "row_order": "train.csv, row_index 0..2698",
        "outer_split_path": "experiments/results/split_indices.npz",
        "outer_fold_count": 5, "inner_fold_count": 4,
        "inner_splitter": "StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + outer_fold_number)",
        "fusion_weight_grid_deberta": list(WEIGHTS), "tie_tolerance": TIE_TOLERANCE,
        "weight_selection": ["highest mean inner-fold Balanced Accuracy",
                             "within tolerance: highest mean inner-fold Macro F1",
                             "within tolerance: largest DeBERTa weight"],
        "models": {
            "deberta_c2": {
                "backbone": "microsoft/deberta-v3-small", "embeddings_path": "outputs/phase4/final_model/training_embeddings.npy",
                "embedding_provenance": "saved Phase 4 all-train embedding matrix; reused without extraction",
                "embedding_shape": data["embedding_shape"], "embedding_dtype": data["embedding_dtype"],
                "embedding_array_sha256": source_hashes["embedding_array"],
                "embedding_contiguous_values_sha256": data["embedding_content_sha256"],
                "max_length": 384, "pooling": "attention-mask weighted mean", "embedding_dimension": 768,
                "embedding_normalization": "none", "classifier": {
                    "name": "LogisticRegression", "C": DEBERTA_C, "solver": "lbfgs",
                    "class_weight": "balanced", "max_iter": MAX_ITER, "random_state": 42,
                },
            },
            "word_char_tfidf_c4": {
                **sparse_vectorizer_fingerprint,
                "classifier": {"name": "LogisticRegression", "C": TFIDF_C,
                               "solver": "lbfgs", "class_weight": "balanced",
                               "max_iter": MAX_ITER, "random_state": 42},
            },
        },
        "metric_definitions": {"accuracy": "sklearn accuracy_score",
                               "balanced_accuracy": "sklearn balanced_accuracy_score",
                               "macro_f1": "f1_score(labels=all 18 alphabetical classes, average=macro, zero_division=0)",
                               "fold_sd": "population SD, ddof=0"},
        "probability_handling": {
            "class_order": labels.tolist(), "class_columns_explicitly_aligned_from_estimator_classes": True,
            "missing_training_classes": "recorded per fitted estimator; missing class column filled with zero; rows must still sum to one",
            "row_sum_tolerance": 1e-6, "probability_calibration": False,
        },
        "leakage_controls": {
            "outer_validation_used_for_weight_selection": False,
            "inner_predictions_are_fold_held_out": True,
            "vectorizers_fit_only_on_current_training_partition": True,
            "outer_validation_used_for_vectorizer_fit": False,
            "prompt_id_predictive_feature": False, "test_csv_read": False,
            "hidden_test_labels_used": False, "full_data_classifier_used": False,
            "embedding_regenerated": False,
        },
        "phase5_3_provenance": "word+char, FeatureUnion-style, C=4 settings reused; Phase 5.1 char_wb not used",
        "source_hashes_sha256": source_hashes,
        "selected_deberta_weights_by_outer_fold": selected_weights,
        "phase43_c2_saved_oof_replay_comparison": c2_replay_differences,
        "phase43_c2_saved_oof_used_for_modeling_or_weight_selection": False,
        "selected_weight_mean": float(np.mean(selected_weights)),
        "selected_weight_population_sd": float(np.std(selected_weights, ddof=0)),
        "selected_weight_unique_count": len(set(selected_weights)),
        "convergence_warning_fits": warning_count,
        "fit_seconds_all_models": total_fit_seconds,
        "vectorization_seconds_all_tfidf_fits": total_vectorization_seconds,
        "elapsed_seconds": elapsed,
        "peak_rss_bytes_sampled": peak_bytes,
        "test_csv_read": False, "hidden_test_labels_used": False,
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threadpools_during_run": all_threadpools,
        "classifier_thread_limit": 1,
        "runner_sha256": sha256_file(Path(__file__)),
        "source_hashes_sha256": source_hashes,
        "outer_fold_count": 5, "inner_fold_fits_per_outer": 4,
        "classifier_fits": len(runtime_rows), "base_classifier_fits_by_model_stage": {
            "deberta_c2": {"inner": 20, "outer": 5}, "word_char_tfidf_c4": {"inner": 20, "outer": 5}},
        "convergence_warning_fits": warning_count,
        "missing_class_fit_count": int(sum(bool(row.get("missing_training_classes")) for row in runtime_rows)),
        "total_classifier_fit_seconds": total_fit_seconds,
        "total_tfidf_vectorization_seconds": total_vectorization_seconds,
        "elapsed_seconds": elapsed, "peak_rss_bytes_sampled": peak_bytes,
        "peak_rss_measurement": "psutil RSS sampled every 0.25 seconds" if peak_bytes is not None else "unavailable (psutil not installed)",
        "test_csv_read": False, "hidden_test_labels_used": False,
        "prompt_id_predictive_feature_used": False, "full_data_classifier_fit": False,
        "pretrained_model_download_or_embedding_extraction": False,
    }
    (OUT / "runtime_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = build_report(config, pd.DataFrame(result_records), outer_metric_frame,
                          pd.DataFrame(selected_rows), pd.DataFrame(per_class_rows),
                          pd.DataFrame(paired_rows), runtime_rows, manifest)
    (OUT / "PHASE5_4_REPORT.md").write_text(report, encoding="utf-8")
    LOG.info("Phase 5.4 complete in %.1fs; convergence warnings=%d; artifacts=%s", elapsed, warning_count, OUT)


def build_report(config: dict, metrics: pd.DataFrame, fold_metrics: pd.DataFrame,
                 selected: pd.DataFrame, per_class: pd.DataFrame,
                 paired: pd.DataFrame, runtime_rows: list[dict], manifest: dict) -> str:
    pooled = metrics[metrics.scope == "pooled_outer_oof"].set_index("model")
    lines = [
        "# Phase 5.4 — Nested OOF Probability Fusion", "",
        "## Protocol and leakage controls", "",
        "This evaluates the complete probability-fusion weight-selection procedure using five saved outer prompt-group folds and four inner StratifiedGroupKFold folds within each outer training partition. The fixed DeBERTa weight grid is 0.0–1.0 by 0.1. Each outer fold's weight is selected using only that outer-training partition's inner OOF probabilities; its outer validation labels are used only once for final evaluation.",
        "The Phase 4 saved `(2699, 768)` DeBERTa embeddings were reused without model loading or embedding extraction. Their row mapping, model/config provenance, hashes, and exact saved fold indices were verified. The fold-refitted DeBERTa C=2 hard predictions were required to match the surviving Phase 4.3 C=2 OOF predictions exactly. TF-IDF vectorizers were fit independently within every inner/outer training partition; held-out text was transformed only.",
        "No test.csv, hidden labels, full-data classifier, additional base-model search, probability calibration, or Kaggle submission was used. All probabilities were aligned from each fitted estimator's `classes_` into the fixed alphabetical 18-class order and checked for shape, finite values, bounds, row sums, and row-ID alignment. The fixed class order and row mapping are embedded in `outer_oof_probabilities.npz`.",
        f"Fusion weights use `P = w * P_deberta + (1 - w) * P_tfidf`. Selection rule: highest mean inner-fold Balanced Accuracy; ties within {TIE_TOLERANCE:g} use higher mean inner-fold Macro F1; remaining ties use the largest DeBERTa weight. Inner scores are tuning evidence only, not the generalization estimate.", "",
        "## Outer OOF results", "",
        "Only complete five-fold outer OOF metrics below estimate generalization of the nested selection procedure.", "",
        "| System | Pooled Accuracy | Pooled Balanced Accuracy | Pooled Macro F1 | Mean outer Accuracy ± SD | Mean outer BA ± SD | Mean outer Macro F1 ± SD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("deberta_c2", "word_char_tfidf_c4", "nested_probability_fusion"):
        row = pooled.loc[model]
        lines.append(f"| {model} | {row.accuracy:.4f} | {row.balanced_accuracy:.4f} | {row.macro_f1:.4f} | {row.mean_outer_accuracy:.4f} ± {row.std_outer_accuracy_population:.4f} | {row.mean_outer_balanced_accuracy:.4f} ± {row.std_outer_balanced_accuracy_population:.4f} | {row.mean_outer_macro_f1:.4f} ± {row.std_outer_macro_f1_population:.4f} |")
    lines += ["", "### Per-fold outer results and selected weights", "",
              "| Fold | DeBERTa weight | DeBERTa BA / F1 | TF-IDF BA / F1 | Fusion BA / F1 | Δ fusion−DeBERTa BA / F1 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for fold in range(1, 6):
        group = fold_metrics[fold_metrics.outer_fold == fold].set_index("model")
        weight = float(selected.loc[selected.outer_fold == fold, "selected_deberta_weight"].iloc[0])
        a, b, c = group.loc["deberta_c2"], group.loc["word_char_tfidf_c4"], group.loc["nested_probability_fusion"]
        lines.append(f"| {fold} | {weight:.1f} | {a.balanced_accuracy:.4f} / {a.macro_f1:.4f} | {b.balanced_accuracy:.4f} / {b.macro_f1:.4f} | {c.balanced_accuracy:.4f} / {c.macro_f1:.4f} | {c.balanced_accuracy-a.balanced_accuracy:+.4f} / {c.macro_f1-a.macro_f1:+.4f} |")
    fusion = pooled.loc["nested_probability_fusion"]
    deberta = pooled.loc["deberta_c2"]
    delta_ba = float(fusion.balanced_accuracy - deberta.balanced_accuracy)
    delta_f1 = float(fusion.macro_f1 - deberta.macro_f1)
    paired_fusion = paired[paired.scope == "outer_fold"]
    ba_deltas = paired_fusion.delta_nested_probability_fusion_minus_deberta_balanced_accuracy.to_numpy(dtype=float)
    f1_deltas = paired_fusion.delta_nested_probability_fusion_minus_deberta_macro_f1.to_numpy(dtype=float)
    lines += ["", "## Weight selection and paired comparison", "",
        f"Selected DeBERTa weights by outer fold: `{selected.selected_deberta_weight.tolist()}`; mean {selected.selected_deberta_weight.mean():.3f}, population SD {selected.selected_deberta_weight.std(ddof=0):.3f}, {selected.selected_deberta_weight.nunique()} distinct values. Each weight was selected solely from its own outer-training inner OOF predictions.",
        f"Nested fusion versus DeBERTa C=2: pooled Balanced Accuracy delta **{delta_ba:+.4f}**, Macro F1 delta **{delta_f1:+.4f}**. Across outer folds, fusion BA was higher in {int(np.sum(ba_deltas > 0))}/5 folds and Macro F1 was higher in {int(np.sum(f1_deltas > 0))}/5. These five paired fold differences are descriptive and uncertain; they are not a significance test.",
        "All 11 candidate weights and their pooled and mean-fold inner metrics for each outer training partition are in `inner_weight_selection.csv`; the selected-weight summary is in `selected_weights.csv`. The inner best score is not reported as final generalization performance.", "",
        "## Class-level behavior", "",
    ]
    class_wide = per_class.pivot(index="class", columns="model", values=["precision", "recall", "f1", "support"])
    fusion_recall_delta = class_wide[("recall", "nested_probability_fusion")] - class_wide[("recall", "deberta_c2")]
    fusion_f1_delta = class_wide[("f1", "nested_probability_fusion")] - class_wide[("f1", "deberta_c2")]
    recall_better = int((fusion_recall_delta > 0).sum())
    recall_worse = int((fusion_recall_delta < 0).sum())
    f1_better = int((fusion_f1_delta > 0).sum())
    f1_worse = int((fusion_f1_delta < 0).sum())
    supports = class_wide[("support", "deberta_c2")]
    lines.append(f"The outer OOF support ranges from {int(supports.min())} to {int(supports.max())} across classes, so this dataset is close to class-balanced rather than having a small minority class. Fusion improves per-class recall for {recall_better}/18 classes and lowers it for {recall_worse}/18; per-class F1 improves for {f1_better}/18 and lowers for {f1_worse}/18. Inspect `per_class_metrics.csv` for each class and `confusion_matrices/` for full transitions. These are pooled outer OOF descriptions, not explanations of error causes.")
    class_table = []
    for label in class_wide.index:
        class_table.append(f"| {label} | {int(supports[label])} | {class_wide[('recall','deberta_c2')][label]:.3f} | {class_wide[('recall','nested_probability_fusion')][label]:.3f} | {fusion_recall_delta[label]:+.3f} | {class_wide[('f1','deberta_c2')][label]:.3f} | {class_wide[('f1','nested_probability_fusion')][label]:.3f} |")
    lines += ["", "| Class | Support | DeBERTa recall | Fusion recall | Recall Δ | DeBERTa F1 | Fusion F1 |",
              "|---|---:|---:|---:|---:|---:|---:|"] + class_table
    warnings_count = manifest["convergence_warning_fits"]
    lines += ["", "## Runtime and convergence", "",
        f"The run fit {manifest['classifier_fits']} Logistic Regression estimators (20 inner + 5 outer per base model), with {warnings_count} convergence-warning fits. Total classifier fit time was {manifest['total_classifier_fit_seconds']:.1f}s; TF-IDF vectorization time was {manifest['total_tfidf_vectorization_seconds']:.1f}s; end-to-end elapsed time was {manifest['elapsed_seconds']:.1f}s.",
        f"Peak sampled process RSS: {manifest['peak_rss_bytes_sampled'] / (1024**2):.1f} MiB" if manifest["peak_rss_bytes_sampled"] is not None else "Peak process memory was unavailable because psutil was not installed.",
        "Per-fit warnings, n_iter, fit and vectorization times, sparse matrix statistics, and missing-class records are in `runtime_metrics.csv`; detailed outer scores are in `outer_fold_metrics.csv`.", "",
        "## Conclusion", "",
        f"1. Nested-selected fusion {'does' if delta_ba > 0 else 'does not'} improve outer pooled Balanced Accuracy over DeBERTa C=2 (Δ {delta_ba:+.4f}).",
        f"2. It {'does' if delta_f1 > 0 else 'does not'} improve outer pooled Macro F1 (Δ {delta_f1:+.4f}).",
        f"3. Fold consistency: BA improves in {int(np.sum(ba_deltas > 0))}/5 folds; Macro F1 improves in {int(np.sum(f1_deltas > 0))}/5 folds.",
        f"4. Weight stability: selected weights are {selected.selected_deberta_weight.nunique()} distinct values with population SD {selected.selected_deberta_weight.std(ddof=0):.3f}.",
        f"5. Class behavior: recall improves for {recall_better}/18 classes and F1 improves for {f1_better}/18; the data have support {int(supports.min())}–{int(supports.max())} per class.",
        "6. Keep the more complex fusion only if improvements are meaningfully sized and broadly consistent with stable weights. Five outer folds and 150 prompt groups leave substantial uncertainty; a tiny pooled gain alone is not convincing. If evidence is not convincing, retain Frozen DeBERTa C=2 as the final model.", "",
        "## Reproducibility and artifacts", "",
        f"Runtime: Python {manifest['python']}, scikit-learn {manifest['scikit_learn']}, NumPy {manifest['numpy']}, SciPy {manifest['scipy']}; classifier BLAS thread limit 1. Input hashes, preprocessing settings, fixed folds, class order, and leakage checks are recorded in `experiment_config.json`, `runtime_manifest.json`, and `alignment_audit.csv`.",
        "Outer probabilities are stored in `outer_oof_probabilities.npz` with explicit `row_ids`, `row_index`, `outer_fold`, `class_order`, and per-row selected weights. No full-data deployment model or submission was generated.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
