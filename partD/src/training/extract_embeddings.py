"""Frozen Transformer embeddings followed by grouped Logistic Regression.

This module imports torch/Transformers only when the command is executed, so the
TF-IDF baseline remains usable in a CPU-only environment.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_dataset
from src.data.splits import make_group_splits
from src.evaluation.metrics import classification_metrics


def _encode(texts, tokenizer, encoder, device, max_length: int, batch_size: int):
    import torch
    encoder.eval(); chunks = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = encoder(**batch)
            hidden = output.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            chunks.append((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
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
    tokenizer = AutoTokenizer.from_pretrained(model_name); encoder = AutoModel.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); encoder.to(device)
    emb = _encode(train["text"].tolist(), tokenizer, encoder, device, int(config.get("max_length", 512)), int(config.get("batch_size", 16)))
    labels = sorted(train["model"].unique()); label_to_id = {v: i for i, v in enumerate(labels)}
    y = train["model"].map(label_to_id).to_numpy(); splits = make_group_splits(train["model"], train["prompt_id"], int(config.get("n_splits", 5)), int(config.get("seed", 42)), base_dir / "experiments/results")
    oof = np.empty(len(train), dtype=int); fold_rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        clf = LogisticRegression(C=float(config.get("classifier_C", 4.0)), max_iter=2000,
                                 class_weight="balanced", random_state=int(config.get("seed", 42)))
        clf.fit(emb[tr], y[tr]); pred = clf.predict(emb[va]); oof[va] = pred
        fold_rows.append({"fold": fold, "accuracy": accuracy_score(y[va], pred), "balanced_accuracy": balanced_accuracy_score(y[va], pred)})
    metrics = classification_metrics(y, oof, list(range(len(labels))))
    metrics.update({"model_name": model_name, "embedding_dim": int(emb.shape[1]), "device": str(device),
                    "fold_balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in fold_rows]))})
    out = base_dir / "experiments/results"; pred_dir = base_dir / "experiments/predictions"; out.mkdir(parents=True, exist_ok=True); pred_dir.mkdir(parents=True, exist_ok=True)
    (out / "frozen_embedding_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(out / "frozen_embedding_fold_scores.csv", index=False)
    pd.DataFrame({"id": train["id"], "prompt_id": train["prompt_id"], "true_model": train["model"], "predicted_model": [labels[i] for i in oof]}).to_csv(pred_dir / "frozen_embedding_oof_predictions.csv", index=False)
    return metrics


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/transformer.yaml"); args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}; print(json.dumps(run(cfg), indent=2))


if __name__ == "__main__": main()
