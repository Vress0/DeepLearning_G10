import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.models.lora import add_lora
from src.data.preprocessing import load_dataset

torch.manual_seed(42)
df = load_dataset("train.csv")
labels = sorted(df.model.unique())
mapping = {x: i for i, x in enumerate(labels)}
texts = df.text.iloc[:4].tolist()
y = torch.tensor(df.model.iloc[:4].map(mapping).to_numpy(), device="cuda")
name = "microsoft/deberta-v3-small"
tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
batch = tok(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
batch = {k: v.to("cuda") for k, v in batch.items()}
batch["labels"] = y
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(labels), local_files_only=True)
model.to(device="cuda", dtype=torch.float32)
model = add_lora(model, r=8, alpha=16, dropout=.05, target_modules=["query_proj", "key_proj", "value_proj"])
params_lora, params_head = [], []
for n, p in model.named_parameters():
    if p.requires_grad:
        (params_head if "modules_to_save.default" in n else params_lora).append(p)
optimizer = torch.optim.AdamW([{"params": params_lora, "lr": 1e-3}, {"params": params_head, "lr": 1e-2}], weight_decay=.01)
scaler = torch.amp.GradScaler("cuda")
model.config.use_cache = False
for i in range(9):
    model.train(); optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16): out = model(**batch)
    loss = out.loss
    print("step", i, "loss", float(loss.detach()), flush=True)
    if i == 8: break
    scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
