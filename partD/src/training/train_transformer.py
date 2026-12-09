"""Grouped Transformer fine-tuning with optional PEFT LoRA."""
from __future__ import annotations
import argparse, json, random, sys, time, os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_dataset
from src.data.splits import load_group_splits, make_group_splits
from src.evaluation.metrics import classification_metrics
from src.evaluation.visualize import save_loss_curve

# Transformers 5 may attempt to fetch optional hub kernels during train mode.
# The project uses standard PyTorch kernels; avoid hidden network dependencies.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


def _output_root(config: dict, use_lora: bool) -> Path:
    value = config.get("training_output_dir")
    if value is None:
        value = "outputs/phase3/lora" if use_lora else "outputs/phase3/full_finetuning"
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _seed(value: int):
    random.seed(value); np.random.seed(value)
    import torch
    torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)


class TextDataset:
    def __init__(self, texts, labels, tokenizer, max_length):
        self.tokens = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length)
        self.labels = np.asarray(labels, dtype=np.int64)
    def __len__(self): return len(self.labels)
    def __getitem__(self, index):
        import torch
        item = {key: torch.tensor(value[index], dtype=torch.long) for key, value in self.tokens.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def _evaluate(model, loader, device, n_classes: int):
    import torch
    model.eval(); losses = []; truth = []; predictions = []; probabilities = []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}; output = model(**batch)
            losses.append(float(output.loss.detach().cpu())); truth.extend(batch["labels"].cpu().numpy()); predictions.extend(output.logits.argmax(-1).cpu().numpy()); probabilities.extend(output.logits.float().softmax(-1).cpu().numpy())
    m = classification_metrics(truth, predictions, list(range(n_classes))); m["loss"] = float(np.mean(losses)) if losses else float("nan"); m["predictions"] = predictions; m["probabilities"] = probabilities; return m


def run(config: dict, base_dir: Path = ROOT, use_lora: bool = False, fold: int | None = None) -> dict:
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise ImportError("Transformer training requires torch and transformers") from exc
    seed = int(config.get("seed", 42))
    data_cfg = config.get("data", {}); path = Path(data_cfg.get("train_path", "train.csv"))
    if not path.is_absolute(): path = base_dir / path
    train = load_dataset(path, train=True); labels = sorted(train["model"].unique()); mapping = {v: i for i, v in enumerate(labels)}
    y = train["model"].map(mapping).to_numpy(); split_path = base_dir / "experiments/results/split_indices.npz"
    splits = load_group_splits(split_path, y, train["prompt_id"]) if split_path.exists() else make_group_splits(y, train["prompt_id"], int(config.get("n_splits", 5)), seed, base_dir / "experiments/results")
    fold = 0 if fold is None else int(fold)
    if fold < 0 or fold >= len(splits): raise ValueError(f"fold must be between 0 and {len(splits)-1}")
    _seed(seed + fold)
    tr_idx, va_idx = splits[fold]
    name = config.get("model_name", "microsoft/deberta-v3-small"); local_only = bool(config.get("local_files_only", True)); tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_only)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(labels), id2label={i: x for i, x in enumerate(labels)}, label2id=mapping, local_files_only=local_only)
    if getattr(model.config, "pad_token_id", None) is None: model.config.pad_token_id = tokenizer.pad_token_id
    if use_lora:
        from src.models.lora import add_lora
        lc = config.get("lora", {}); model = add_lora(model, int(lc.get("r", 8)), int(lc.get("alpha", 16)), float(lc.get("dropout", .05)), lc.get("target_modules"))
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or not any("lora_" in name for name in trainable): raise RuntimeError("LoRA adapters are not trainable")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The DeBERTa Hub checkpoint advertises fp16 weights. Keep optimizer master
    # weights in fp32 and let autocast handle fp16 activations safely.
    model.to(device=device, dtype=torch.float32)
    max_length = int(config.get("max_length", 384)); batch_size = int(config.get("batch_size", 4))
    if use_lora:
        model.config.use_cache = False
    elif bool(config.get("gradient_checkpointing", True)):
        model.config.use_cache = False
    if bool(config.get("gradient_checkpointing", True)) and not use_lora:
        model.gradient_checkpointing_enable()
    train_loader = DataLoader(TextDataset(train.iloc[tr_idx]["text"], y[tr_idx], tokenizer, max_length), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TextDataset(train.iloc[va_idx]["text"], y[va_idx], tokenizer, max_length), batch_size=batch_size)
    if use_lora:
        adapter_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "modules_to_save.default" in n]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n and "modules_to_save.default" not in n]
        groups = [{"params": adapter_params, "lr": float(config.get("learning_rate", 1e-4))}]
        if head_params: groups.append({"params": head_params, "lr": float(config.get("head_learning_rate", 2e-4))})
        if other_params: groups.append({"params": other_params, "lr": float(config.get("learning_rate", 1e-4))})
        optimizer = torch.optim.AdamW(groups, weight_decay=float(config.get("weight_decay", .01)))
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config.get("learning_rate", 2e-5)), weight_decay=float(config.get("weight_decay", .01)))
    epochs = int(config.get("epochs", 3)); accum = max(1, int(config.get("gradient_accumulation_steps", 1))); total_steps = (len(train_loader) * epochs + accum - 1) // accum
    warmup = int(total_steps * float(config.get("warmup_ratio", .1))); scheduler_fn = get_cosine_schedule_with_warmup if config.get("scheduler", "linear") == "cosine" else get_linear_schedule_with_warmup; scheduler = scheduler_fn(optimizer, warmup, total_steps)
    use_amp = bool(config.get("fp16", True)) and device.type == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output_root = _output_root(config, use_lora)
    if base_dir != ROOT and not Path(config.get("training_output_dir", "")).is_absolute():
        output_root = base_dir / (config.get("training_output_dir") or ("outputs/phase3/lora" if use_lora else "outputs/phase3/full_finetuning"))
    out = output_root / f"fold_{fold + 1}"; out.mkdir(parents=True, exist_ok=True); history = []; best = float("inf"); best_state = None; stale = 0; patience = int(config.get("patience", 2)); started = time.perf_counter()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    best_predictions = None; best_probabilities = None; best_row = None
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train(); optimizer.zero_grad(set_to_none=True); running = []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp): loss = model(**batch).loss / accum
            scaler.scale(loss).backward(); running.append(float(loss.detach().cpu()) * accum)
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("max_grad_norm", 1.0))); scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            log_every = int(config.get("log_every_steps", 100))
            if step % log_every == 0:
                print(f"fold={fold+1} epoch={epoch}/{epochs} step={step}/{len(train_loader)} loss={float(loss.detach().cpu()) * accum:.4f} cuda_allocated_mib={torch.cuda.memory_allocated(device)/1024**2:.0f}", flush=True)
        val = _evaluate(model, valid_loader, device, len(labels)); row = {"epoch": epoch, "train_loss": float(np.mean(running)), "validation_loss": val["loss"], "accuracy": val["accuracy"], "balanced_accuracy": val["balanced_accuracy"], "precision_macro": val["precision_macro"], "recall_macro": val["recall_macro"], "f1_macro": val["f1_macro"], "epoch_seconds": time.perf_counter() - epoch_started}; history.append(row); print(row)
        if val["loss"] < best:
            best = val["loss"]; stale = 0; best_row = row.copy(); model.save_pretrained(out / "best_model"); tokenizer.save_pretrained(out / "best_model")
            best_state = val["predictions"]; best_predictions = val["predictions"]; best_probabilities = val["probabilities"]
        else:
            stale += 1
            if stale >= patience: break
    elapsed = time.perf_counter() - started; history_df = pd.DataFrame(history); history_df.to_csv(out / "epoch_metrics.csv", index=False)
    for column, name_plot in (("train_loss", "training_loss"), ("validation_loss", "validation_loss"), ("f1_macro", "validation_macro_f1"), ("balanced_accuracy", "validation_balanced_accuracy")):
        fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(history_df["epoch"], history_df[column], marker="o"); ax.set(xlabel="Epoch", ylabel=column, title=name_plot.replace("_", " ").title()); fig.tight_layout(); fig.savefig(out / f"{name_plot}.png", dpi=200); plt.close(fig)
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    config_out = dict(config); config_out.update({"use_lora": use_lora, "fold": fold + 1, "seed": seed + fold, "device": str(device), "training_seconds": elapsed, "n_train": len(tr_idx), "n_valid": len(va_idx), "peak_cuda_memory_bytes": peak_memory}); (out / "experiment_config.yaml").write_text(yaml.safe_dump(config_out, sort_keys=False), encoding="utf-8"); (out / "training_summary.json").write_text(json.dumps({"best_validation_loss": best, "training_seconds": elapsed, "peak_cuda_memory_bytes": peak_memory, **(best_row or {})}, indent=2), encoding="utf-8")
    if best_state is None: raise RuntimeError("No best checkpoint was selected")
    (out / "metrics.json").write_text(json.dumps(best_row or {}, indent=2), encoding="utf-8")
    pred = pd.DataFrame({"row_index": va_idx, "id": train.iloc[va_idx]["id"].to_numpy(), "prompt_id": train.iloc[va_idx]["prompt_id"].to_numpy(), "true_model": train.iloc[va_idx]["model"].to_numpy(), "predicted_model": [labels[i] for i in best_predictions]})
    pred.to_csv(out / "validation_predictions.csv", index=False)
    best_probabilities = np.asarray(best_probabilities, dtype=float)
    pd.DataFrame({"row_index": va_idx, **{f"prob_{label}": best_probabilities[:, i] for i, label in enumerate(labels)}}).to_csv(out / "validation_probabilities.csv", index=False)
    true_names = train.iloc[va_idx]["model"].astype(str).to_numpy()
    predicted_names = np.asarray([labels[i] for i in best_predictions])
    cm = classification_metrics(true_names, predicted_names, labels)
    pd.DataFrame(cm["confusion_matrix"], index=labels, columns=labels).to_csv(out / "confusion_matrix.csv", index_label="true_model")
    pd.DataFrame(cm["classification_report"]).T.to_csv(out / "classification_report.csv", index_label="class")
    return history[-1] if history else {}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/transformer.yaml"); p.add_argument("--lora", action="store_true"); p.add_argument("--fold", type=int, help="1-based fold; omit with --all-folds"); p.add_argument("--all-folds", action="store_true"); args = p.parse_args(); cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    try:
        if args.all_folds:
            fold_count = int(cfg.get("n_splits", 5)); results = [run(cfg, use_lora=args.lora, fold=i) for i in range(fold_count)]
            output_root = _output_root(cfg, args.lora)
            all_preds = pd.concat([pd.read_csv(output_root / f"fold_{i+1}" / "validation_predictions.csv") for i in range(fold_count)], ignore_index=True).sort_values("row_index")
            all_probs = pd.concat([pd.read_csv(output_root / f"fold_{i+1}" / "validation_probabilities.csv") for i in range(fold_count)], ignore_index=True).sort_values("row_index")
            if all_preds["row_index"].duplicated().any() or len(all_preds) != len(load_dataset(ROOT / cfg.get("data", {}).get("train_path", "train.csv"), train=True)):
                raise RuntimeError("Fold validation predictions do not form a complete, unique OOF set")
            all_preds.to_csv(output_root / "oof_predictions.csv", index=False); all_probs.to_csv(output_root / "oof_probabilities.csv", index=False)
            class_names = sorted(all_preds["true_model"].unique()); class_to_id = {label: i for i, label in enumerate(class_names)}
            overall = classification_metrics(all_preds["true_model"].map(class_to_id), all_preds["predicted_model"].map(class_to_id), list(range(len(class_names))))
            fold_scores = []
            for i in range(fold_count):
                part = pd.read_csv(output_root / f"fold_{i+1}" / "validation_predictions.csv"); fold_metrics = classification_metrics(part["true_model"].map(class_to_id), part["predicted_model"].map(class_to_id), list(range(len(class_names))))
                summary = json.loads((output_root / f"fold_{i+1}" / "training_summary.json").read_text(encoding="utf-8")); fold_scores.append({"fold": i+1, **{k: fold_metrics[k] for k in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro")}, "training_seconds": summary["training_seconds"], "peak_cuda_memory_bytes": summary["peak_cuda_memory_bytes"]})
            overall.update({"fold_scores": fold_scores, "fold_balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in fold_scores])), "fold_balanced_accuracy_std": float(np.std([x["balanced_accuracy"] for x in fold_scores])), "fold_macro_f1_mean": float(np.mean([x["f1_macro"] for x in fold_scores])), "fold_macro_f1_std": float(np.std([x["f1_macro"] for x in fold_scores]))})
            (output_root / "metrics.json").write_text(json.dumps(overall, indent=2), encoding="utf-8"); pd.DataFrame(fold_scores).to_csv(output_root / "fold_scores.csv", index=False)
            pd.DataFrame(overall["confusion_matrix"], index=class_names, columns=class_names).to_csv(output_root / "confusion_matrix.csv", index_label="true_model")
            pd.DataFrame(overall["classification_report"]).T.to_csv(output_root / "classification_report.csv", index_label="class")
            print(json.dumps({k: overall[k] for k in ("accuracy", "balanced_accuracy", "f1_macro", "fold_balanced_accuracy_mean", "fold_balanced_accuracy_std")}, indent=2))
        else:
            fold = None if args.fold is None else args.fold - 1
            print(json.dumps(run(cfg, use_lora=args.lora, fold=fold), indent=2))
    except ImportError as exc: raise SystemExit(str(exc)) from exc


if __name__ == "__main__": main()
