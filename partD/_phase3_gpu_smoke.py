import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "microsoft/deberta-v3-small"
tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=18, local_files_only=True)
model.to(device="cuda", dtype=torch.float32)
model.config.use_cache = False
model.gradient_checkpointing_enable()
batch = tokenizer(["A short validation sentence."] * 4, padding=True, truncation=True,
                  max_length=384, return_tensors="pt").to("cuda")
batch["labels"] = torch.tensor([0, 1, 2, 3], device="cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
scaler = torch.amp.GradScaler("cuda")
torch.cuda.reset_peak_memory_stats()
model.train()
optimizer.zero_grad(set_to_none=True)
print("start", flush=True)
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = model(**batch).loss
print("forward", float(loss.detach()), flush=True)
scaler.scale(loss).backward()
print("backward", flush=True)
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
print("optimizer_step", "peak_allocated_mib", torch.cuda.max_memory_allocated() / 1024**2, flush=True)
