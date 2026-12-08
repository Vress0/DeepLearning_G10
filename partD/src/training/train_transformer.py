"""Grouped Transformer fine-tuning with optional PEFT LoRA."""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_dataset
from src.data.splits import load_group_splits, make_group_splits
from src.evaluation.metrics import classification_metrics
from src.evaluation.visualize import save_loss_curve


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


def _evaluate(model, loader, device):
    import torch
    model.eval(); losses = []; truth = []; predictions = []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}; output = model(**batch)
            losses.append(float(output.loss.detach().cpu())); truth.extend(batch["labels"].cpu().numpy()); predictions.extend(output.logits.argmax(-1).cpu().numpy())
    m = classification_metrics(truth, predictions); m["loss"] = float(np.mean(losses)) if losses else float("nan"); return m


def run(config: dict, base_dir: Path = ROOT, use_lora: bool = False, fold: int | None = None) -> dict:
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise ImportError("Transformer training requires torch and transformers") from exc
    seed = int(config.get("seed", 42)); _seed(seed)
    data_cfg = config.get("data", {}); path = Path(data_cfg.get("train_path", "train.csv"))
    if not path.is_absolute(): path = base_dir / path
    train = load_dataset(path, train=True); labels = sorted(train["model"].unique()); mapping = {v: i for i, v in enumerate(labels)}
    y = train["model"].map(mapping).to_numpy(); split_path = base_dir / "experiments/results/split_indices.npz"
    splits = load_group_splits(split_path, y, train["prompt_id"]) if split_path.exists() else make_group_splits(y, train["prompt_id"], int(config.get("n_splits", 5)), seed, base_dir / "experiments/results")
    fold = 0 if fold is None else int(fold)
    if fold < 0 or fold >= len(splits): raise ValueError(f"fold must be between 0 and {len(splits)-1}")
    tr_idx, va_idx = splits[fold]
    name = config.get("model_name", "microsoft/deberta-v3-small"); tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(labels), id2label={i: x for i, x in enumerate(labels)}, label2id=mapping)
    if getattr(model.config, "pad_token_id", None) is None: model.config.pad_token_id = tokenizer.pad_token_id
    if use_lora:
        from src.models.lora import add_lora
        lc = config.get("lora", {}); model = add_lora(model, int(lc.get("r", 8)), int(lc.get("alpha", 16)), float(lc.get("dropout", .05)), lc.get("target_modules"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    max_length = int(config.get("max_length", 512)); batch_size = int(config.get("batch_size", 8))
    train_loader = DataLoader(TextDataset(train.iloc[tr_idx]["text"], y[tr_idx], tokenizer, max_length), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TextDataset(train.iloc[va_idx]["text"], y[va_idx], tokenizer, max_length), batch_size=batch_size)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config.get("learning_rate", 2e-5)), weight_decay=float(config.get("weight_decay", .01)))
    epochs = int(config.get("epochs", 3)); accum = max(1, int(config.get("gradient_accumulation_steps", 1))); total_steps = (len(train_loader) * epochs + accum - 1) // accum
    warmup = int(total_steps * float(config.get("warmup_ratio", .1))); scheduler_fn = get_cosine_schedule_with_warmup if config.get("scheduler", "linear") == "cosine" else get_linear_schedule_with_warmup; scheduler = scheduler_fn(optimizer, warmup, total_steps)
    use_amp = bool(config.get("fp16", True)) and device.type == "cuda"; scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    out = base_dir / config.get("output_dir", "experiments/transformer") / f"fold_{fold + 1}"; out.mkdir(parents=True, exist_ok=True); history = []; best = float("inf"); stale = 0; patience = int(config.get("patience", 2)); started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); running = []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=use_amp): loss = model(**batch).loss / accum
            scaler.scale(loss).backward(); running.append(float(loss.detach().cpu()) * accum)
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("max_grad_norm", 1.0))); scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        val = _evaluate(model, valid_loader, device); row = {"epoch": epoch, "train_loss": float(np.mean(running)), "validation_loss": val["loss"], "accuracy": val["accuracy"], "balanced_accuracy": val["balanced_accuracy"], "f1_macro": val["f1_macro"]}; history.append(row); print(row)
        if val["loss"] < best:
            best = val["loss"]; stale = 0; model.save_pretrained(out / "best_model"); tokenizer.save_pretrained(out / "best_model")
        else:
            stale += 1
            if stale >= patience: break
    elapsed = time.perf_counter() - started; history_df = pd.DataFrame(history); history_df.to_csv(out / "epoch_metrics.csv", index=False); save_loss_curve(history_df, out / "loss_curve.png")
    config_out = dict(config); config_out.update({"use_lora": use_lora, "fold": fold + 1, "device": str(device), "training_seconds": elapsed, "n_train": len(tr_idx), "n_valid": len(va_idx)}); (out / "config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8"); (out / "metrics.json").write_text(json.dumps(history[-1] if history else {}, indent=2), encoding="utf-8")
    # Persist validation predictions so a multi-fold driver can assemble OOF output.
    model.eval(); predictions = []
    with torch.inference_mode():
        for batch in valid_loader:
            batch = {k: v.to(device) for k, v in batch.items()}; predictions.extend(model(**batch).logits.argmax(-1).cpu().numpy())
    pd.DataFrame({"row_index": va_idx, "true_model": train.iloc[va_idx]["model"].to_numpy(), "predicted_model": [labels[i] for i in predictions]}).to_csv(out / "validation_predictions.csv", index=False)
    return history[-1] if history else {}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/transformer.yaml"); p.add_argument("--lora", action="store_true"); p.add_argument("--fold", type=int, help="1-based fold; omit with --all-folds"); p.add_argument("--all-folds", action="store_true"); args = p.parse_args(); cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    try:
        if args.all_folds:
            fold_count = int(cfg.get("n_splits", 5)); results = [run(cfg, use_lora=args.lora, fold=i) for i in range(fold_count)]
            print(json.dumps(results, indent=2))
        else:
            fold = None if args.fold is None else args.fold - 1
            print(json.dumps(run(cfg, use_lora=args.lora, fold=fold), indent=2))
    except ImportError as exc: raise SystemExit(str(exc)) from exc


if __name__ == "__main__": main()
