"""
benchmark_finetune_cost.py — 估計端到端 fine-tuning roberta-base 的時間（只量測速度，不訓練真正的模型）

使用隨機 token（不是競賽資料、沒有標籤），在 MPS 上量測 batch 16、序列長度 256／384 的
forward + backward + AdamW 步驟時間，再換算成 5 折 × 條件 × seed 的總時間。結果寫到 results/finetune_cost_benchmark.csv。
"""
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModel

REV = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
model = AutoModel.from_pretrained("roberta-base", revision=REV, add_pooling_layer=False).to(dev).train()
head = torch.nn.Linear(768, 18).to(dev)
opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-5)
rows = []
for seq in [256, 384]:
    for step in range(13):
        ids = torch.randint(5, 50000, (16, seq), device=dev)
        t0 = time.time()
        h = model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state.mean(1)
        loss = torch.nn.functional.cross_entropy(head(h), torch.randint(0, 18, (16,), device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        if step >= 3:                                   # 前 3 步為暖機
            rows.append({"device": dev, "batch": 16, "seq_len": seq, "seconds_per_step": time.time() - t0})
df = pd.DataFrame(rows)
summ = df.groupby(["device", "batch", "seq_len"]).seconds_per_step.median().reset_index()
steps_per_epoch = -(-1727 // 16)                        # 每折實際更新權重的文章約 1,727 篇
summ["seconds_per_epoch"] = summ.seconds_per_step * steps_per_epoch
for ep in (3, 5):
    for n_runs, lab in [(5 * 2 * 1, "5折×2條件×1seed"), (5 * 2 * 3, "5折×2條件×3seed")]:
        summ[f"hours_{ep}ep_{lab}"] = summ.seconds_per_epoch * ep * n_runs / 3600
summ["peak_mps_memory_GB"] = torch.mps.driver_allocated_memory() / 2**30 if dev == "mps" else float("nan")
Path("results").mkdir(exist_ok=True)
summ.to_csv("results/finetune_cost_benchmark.csv", index=False, encoding="utf-8-sig")
print(summ.round(3).T.to_string())
