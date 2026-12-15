"""Training code shared by the owner Colab notebook and a small offline test."""
from hashlib import sha256
import io
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

MODEL = 'answerdotai/ModernBERT-base'
REVISION = '8949b909ec900327062f0ebf497f51aef5e6f0c8'
TRAIN_SHA = '40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707'
SEED, FOLD, EPOCHS, LENGTH = 42, 0, 2, 512
STEP, MICRO = 16, 8
OUTFILE = 'g10_owner_modernbert_fold0.npz'


def split_csv(raw, heldout, labels):
    if sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError('請選取 Kaggle 原始 train.csv，不要用試算表另存。')
    d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    mask = d.prompt_id.isin(heldout)
    tr, va = d[~mask].reset_index(drop=True), d[mask].reset_index(drop=True)
    if (not d.id.is_unique or len(tr) != 2160 or len(va) != 539
            or set(va.prompt_id) != set(heldout) or len(set(heldout)) != 30
            or len(set(labels)) != 18 or set(tr.model) != set(labels)
            or set(va.model) != set(labels) or set(tr.prompt_id) & set(va.prompt_id)):
        raise ValueError('第 0 折切分或類別錯誤。')
    return tr, va


def tokenize_texts(tokenizer, texts):
    seq = tokenizer(list(texts), truncation=True, max_length=LENGTH,
                    return_attention_mask=False)['input_ids']
    if not seq or min(map(len, seq)) < 2:
        raise ValueError('分詞結果不完整。')
    return seq


def fresh_model(labels, device, cached=False):
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True,
        local_files_only=cached, attn_implementation='sdpa', num_labels=len(labels),
        classifier_pooling='mean', classifier_dropout=.1,
        id2label=dict(enumerate(labels)), label2id={k: i for i, k in enumerate(labels)})
    return model.to(device)


def forward(model, seq, idx):
    device = next(model.parameters()).device
    width = max(len(seq[i]) for i in idx)
    pad = model.config.pad_token_id
    ids = torch.full((len(idx), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for j, i in enumerate(idx):
        n = len(seq[i])
        ids[j, :n] = torch.as_tensor(seq[i])
        mask[j, :n] = 1
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        return model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()


def train_model(model, seq, y, pilot):
    # Pilot uses only training articles. Its weights and optimizer are discarded.
    if len(seq) != len(y) or min(y) < 0 or max(y) >= model.config.num_labels:
        raise ValueError('訓練標籤與文字不符。')
    set_seed(SEED)
    model.train()
    device = next(model.parameters()).device
    train_idx = np.arange(len(y))
    if pilot:
        train_idx = np.argsort([-len(s) for s in seq], kind='stable')[:3*STEP]
    enc, head = [], []
    for name, p in model.named_parameters():
        (enc if name.startswith('model.') else head).append(p)
    if not enc or not head:
        raise ValueError('缺少編碼器或分類頭。')
    opt = torch.optim.AdamW([{'params':enc, 'lr':2e-5},
                             {'params':head, 'lr':3e-4}], weight_decay=.01)
    epochs = 1 if pilot else EPOCHS
    steps = epochs * ((len(train_idx) + STEP - 1) // STEP)
    rng = np.random.default_rng(SEED)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.monotonic()
    step = 0
    for _ in range(epochs):
        order = rng.permutation(train_idx)
        for begin in range(0, len(order), STEP):
            block = order[begin:begin + STEP]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(block), MICRO):
                idx = block[j:j+MICRO]
                scores = forward(model, seq, idx)
                target = torch.as_tensor(y[idx], device=device, dtype=torch.long)
                loss = torch.nn.functional.cross_entropy(scores, target, reduction='sum') / len(block)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            step += 1
            if pilot or step % 30 == 0 or step == steps:
                print('試跑' if pilot else '正式訓練', step, '/', steps, flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
        print('峰值顯存 %.2f GiB' % (torch.cuda.max_memory_allocated()/2**30))
    return time.monotonic() - start, step


@torch.inference_mode()
def predict(model, seq):
    model.eval()
    probs = torch.cat([forward(model, seq, np.arange(i, min(i+MICRO, len(seq)))).softmax(-1).cpu()
                       for i in range(0, len(seq), MICRO)]).numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise ValueError('輸出機率錯誤。')
    return probs


def export(path, valid, labels, probs, steps):
    if steps != 270 or probs.shape != (539, 18) or not valid.id.is_unique:
        raise ValueError('訓練步數或預測筆數錯誤。')
    np.savez_compressed(path, ids=valid.id.to_numpy(str), labels=np.asarray(labels, dtype=str),
                        probs=probs, model=MODEL, revision=REVISION, fold=FOLD, seed=SEED,
                        train_sha=TRAIN_SHA, epochs=EPOCHS, steps=steps)
