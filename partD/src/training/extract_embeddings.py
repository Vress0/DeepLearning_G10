"""Frozen Transformer embeddings followed by grouped Logistic Regression.

This module imports torch/Transformers only when the command is executed, so the
TF-IDF baseline remains usable in a CPU-only environment.
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_dataset
from src.data.splits import load_group_splits, make_group_splits
from src.evaluation.metrics import classification_metrics
from src.evaluation.visualize import save_confusion_matrix


def _encode(texts, tokenizer, encoder, device, max_length: int, batch_size: int, fp16: bool = True):
    import torch
    encoder.eval(); chunks = []
    total = (len(texts) + batch_size - 1) // batch_size
    for batch_number, start in enumerate(range(0, len(texts), batch_size), 1):
        batch = tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(fp16 and device.type == "cuda")):
            output = encoder(**batch)
            hidden = output.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            chunks.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float())
        if batch_number == 1 or batch_number % 10 == 0 or batch_number == total:
            logging.getLogger("frozen_embedding").info("embedding batch %d/%d", batch_number, total)
    return torch.cat(chunks).cpu().numpy()


def run(config: dict, base_dir: Path = ROOT) -> dict:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Frozen embeddings require torch and transformers") from exc
    data_cfg = config.get("data", {}); train_path = Path(data_cfg.get("train_path", "train.csv"))
    if not train_path.is_absolute(): train_path = base_dir / train_path
    train = load_dataset(train_path, train=True)
    model_name = config.get("model_name", "microsoft/deberta-v3-small")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("frozen_embedding")
    started = time.perf_counter()
    local_only = bool(config.get("local_files_only", True))
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only); encoder = AutoModel.from_pretrained(model_name, local_files_only=local_only)
    for parameter in encoder.parameters(): parameter.requires_grad_(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); encoder.to(device)
    max_length = int(config.get("max_length", 512)); pooling = config.get("pooling", "mean")
    if pooling != "mean": raise ValueError("Only attention-mask mean pooling is implemented")
    if encoder.training or any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("Frozen embedding encoder is not fully eval/frozen")
    extraction_batch_size = int(config.get("extraction_batch_size", config.get("batch_size", 16)))
    extraction_started = time.perf_counter(); emb = _encode(train["text"].tolist(), tokenizer, encoder, device, max_length, extraction_batch_size, bool(config.get("fp16", True))); extraction_seconds = time.perf_counter() - extraction_started
    labels = sorted(train["model"].unique()); label_to_id = {v: i for i, v in enumerate(labels)}
    y = train["model"].map(label_to_id).to_numpy()
    split_path = base_dir / "experiments/results/split_indices.npz"
    splits = load_group_splits(split_path, train["model"], train["prompt_id"]) if split_path.exists() else make_group_splits(train["model"], train["prompt_id"], int(config.get("n_splits", 5)), int(config.get("seed", 42)), base_dir / "experiments/results")
    oof = np.empty(len(train), dtype=int); oof_probabilities = np.zeros((len(train), len(labels)), dtype=np.float32); fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        clf = LogisticRegression(C=float(config.get("classifier_C", 4.0)), max_iter=2000,
                                 class_weight="balanced", random_state=int(config.get("seed", 42)))
        clf.fit(emb[tr], y[tr]); pred = clf.predict(emb[va]); oof[va] = pred
        oof_probabilities[va] = clf.predict_proba(emb[va])
        fold_metrics = classification_metrics(y[va], pred, list(range(len(labels))))
        fold_rows.append({"fold": fold, "accuracy": fold_metrics["accuracy"], "balanced_accuracy": fold_metrics["balanced_accuracy"], "f1_macro": fold_metrics["f1_macro"], "n_train": len(tr), "n_valid": len(va)})
    total_seconds = time.perf_counter() - started
    metrics = classification_metrics(y, oof, list(range(len(labels))))
    metrics.update({"model_name": model_name, "tokenizer_name": model_name, "max_length": max_length,
                    "pooling": pooling, "embedding_batch_size": extraction_batch_size, "embedding_dim": int(emb.shape[1]), "device": str(device),
                    "label_mapping": {str(k): int(v) for k, v in label_to_id.items()},
                    "classifier": {"name": "LogisticRegression", "C": float(config.get("classifier_C", 4.0)), "max_iter": 2000, "class_weight": "balanced"},
                    "extraction_seconds": extraction_seconds, "total_seconds": total_seconds,
                    "fold_balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in fold_rows])),
                    "fold_balanced_accuracy_std": float(np.std([x["balanced_accuracy"] for x in fold_rows])),
                    "fold_f1_macro_mean": float(np.mean([x["f1_macro"] for x in fold_rows])),
                    "fold_f1_macro_std": float(np.std([x["f1_macro"] for x in fold_rows]))})
    output_root = Path(config.get("output_dir", "experiments"))
    if not output_root.is_absolute(): output_root = base_dir / output_root
    out = output_root / "results"; pred_dir = output_root / "predictions"; log_dir = output_root / "logs"
    for directory in (out, pred_dir, log_dir): directory.mkdir(parents=True, exist_ok=True)
    (out / "frozen_embedding_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(out / "frozen_embedding_fold_scores.csv", index=False)
    pred_frame = pd.DataFrame({"row_index": np.arange(len(train)), "id": train["id"], "prompt_id": train["prompt_id"], "true_model": train["model"], "predicted_model": [labels[i] for i in oof]})
    pred_frame.to_csv(pred_dir / "frozen_embedding_oof_predictions.csv", index=False)
    pd.DataFrame({"row_index": np.arange(len(train)), "true_model": train["model"].to_numpy(), **{f"prob_{label}": oof_probabilities[:, i] for i, label in enumerate(labels)}}).to_csv(pred_dir / "frozen_embedding_oof_probabilities.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels).to_csv(out / "confusion_matrix.csv", index_label="true_model")
    report = pd.DataFrame(metrics["classification_report"]).T
    report.rename(index={str(i): name for i, name in enumerate(labels)}, inplace=True)
    report.to_csv(out / "classification_report.csv", index_label="class")
    save_confusion_matrix(metrics["confusion_matrix"], labels, out / "confusion_matrix.png", "Frozen DeBERTa Embedding OOF")
    logger.info("Saved frozen embedding artifacts to %s", output_root)
    (log_dir / "frozen_embedding.log").write_text(json.dumps({"model": model_name, "tokenizer": model_name, "device": str(device), "max_length": max_length, "pooling": pooling, "embedding_batch_size": extraction_batch_size, "embedding_dim": int(emb.shape[1]), "extraction_seconds": extraction_seconds, "total_seconds": total_seconds}, indent=2), encoding="utf-8")
    return metrics


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/transformer.yaml"); args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}; print(json.dumps(run(cfg), indent=2))


if __name__ == "__main__": main()
