import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.models.lora import add_lora

name = "microsoft/deberta-v3-small"
tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=18, local_files_only=True)
model.to(device="cuda", dtype=torch.float32)
model = add_lora(model, r=8, alpha=16, dropout=.05,
                 target_modules=["query_proj", "key_proj", "value_proj"])
trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
print("trainable_parameters", sum(p.numel() for _, p in trainable),
      "lora_modules", sum("lora_" in n for n, _ in trainable), flush=True)
model.config.use_cache = False
batch = tokenizer(["tiny test sentence"] * 4, return_tensors="pt", padding=True,
                  truncation=True, max_length=384).to("cuda")
batch["labels"] = torch.tensor([0, 1, 2, 3], device="cuda")
optimizer = torch.optim.AdamW([p for _, p in trainable], lr=2e-5)
scaler = torch.amp.GradScaler("cuda")
torch.cuda.reset_peak_memory_stats()
model.train()
with torch.autocast("cuda", dtype=torch.float16):
    loss = model(**batch).loss
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
print("optimizer_step_ok", "loss", float(loss.detach()),
      "peak_mib", torch.cuda.max_memory_allocated() / 1024**2, flush=True)
