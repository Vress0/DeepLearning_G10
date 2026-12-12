"""Fit the selected frozen DeBERTa + Logistic Regression model on all labels."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocessing import load_dataset
from src.training.extract_embeddings import _encode


def run(config_path: Path, output_dir: Path) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    data_path = Path(config.get("data", {}).get("train_path", "train.csv"))
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    train = load_dataset(data_path, train=True).reset_index(drop=True)
    labels = sorted(train["model"].unique().tolist())
    label_to_id = {label: i for i, label in enumerate(labels)}
    y = train["model"].map(label_to_id).to_numpy(dtype=np.int64)
    if len(labels) != 18 or pd.isna(y).any():
        raise ValueError(f"Expected 18 complete training labels, got {len(labels)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase4_final_frozen")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(output_dir / "training.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    model_name = str(config.get("model_name", "microsoft/deberta-v3-small"))
    max_length = int(config.get("max_length", 384))
    batch_size = int(config.get("extraction_batch_size", 16))
    pooling = str(config.get("pooling", "mean"))
    if pooling != "mean":
        raise ValueError("Phase 4 must use Phase 3 attention-mask mean pooling")

    start = time.perf_counter()
    logger.info("Loading frozen encoder %s from local cache", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    encoder.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Encoder must be in eval mode with all parameters frozen")

    if device.type == "cuda":
        torch.cuda.synchronize()
    extraction_start = time.perf_counter()
    embeddings = _encode(
        train["text"].tolist(), tokenizer, encoder, device,
        max_length=max_length, batch_size=batch_size,
        fp16=bool(config.get("fp16", True)),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    extraction_seconds = time.perf_counter() - extraction_start
    if embeddings.shape != (len(train), int(encoder.config.hidden_size)):
        raise RuntimeError(f"Unexpected embedding matrix shape: {embeddings.shape}")
    np.save(output_dir / "training_embeddings.npy", embeddings)

    classifier = LogisticRegression(
        C=4.0, max_iter=2000, class_weight="balanced", random_state=42,
    )
    classifier.fit(embeddings, y)
    if classifier.classes_.tolist() != list(range(len(labels))):
        raise RuntimeError("Classifier class order differs from the saved label mapping")
    joblib.dump(classifier, output_dir / "classifier.joblib", compress=3)
    (output_dir / "label_classes.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame({
        "row_index": np.arange(len(train)),
        "id": train["id"],
        "prompt_id": train["prompt_id"],
        "label": train["model"],
        "label_id": y,
    }).to_csv(output_dir / "train_row_mapping.csv", index=False)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    summary = {
        "status": "completed",
        "training_rows": int(len(train)),
        "prompt_groups": int(train["prompt_id"].nunique()),
        "class_count": len(labels),
        "model_name": model_name,
        "tokenizer_name": model_name,
        "max_length": max_length,
        "pooling": "attention_mask_mean",
        "normalize_embeddings": False,
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_extraction_batch_size": batch_size,
        "classifier": {
            "name": "LogisticRegression", "C": 4.0, "max_iter": 2000,
            "class_weight": "balanced", "solver": "lbfgs", "random_state": 42,
        },
        "label_classes": labels,
        "label_mapping": label_to_id,
        "device": str(device),
        "gpu_name": gpu_name,
        "cuda_runtime": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "feature_extraction_seconds": extraction_seconds,
        "total_seconds": time.perf_counter() - start,
        "training_data_path": str(data_path),
        "training_embeddings_shape": list(embeddings.shape),
        "validation_metrics": None,
        "note": "Final classifier fit on all labelled training rows after Phase 3 model selection; this is not an independent validation estimate.",
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    actual_config = {
        "source_config": str(config_path.relative_to(ROOT)),
        "model_name": model_name,
        "tokenizer_name": model_name,
        "max_length": max_length,
        "pooling": "attention_mask_mean",
        "normalize_embeddings": False,
        "fp16_autocast_on_cuda": bool(config.get("fp16", True)),
        "embedding_extraction_batch_size": batch_size,
        "classifier": summary["classifier"],
        "seed": 42,
        "training_rows": len(train),
        "label_classes": labels,
        "device": str(device),
    }
    (output_dir / "training_config.yaml").write_text(
        yaml.safe_dump(actual_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    logger.info(
        "Saved final classifier and %d x %d embeddings in %.1fs on %s",
        len(train), embeddings.shape[1], extraction_seconds, device,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/phase4/final_model")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
