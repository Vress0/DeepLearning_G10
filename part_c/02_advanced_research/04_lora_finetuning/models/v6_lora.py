"""Shared by the standalone Colab notebook and the CPU integration test."""
import io
import json
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed

BASE = 'Qwen/Qwen2.5-7B'
REV = 'd149729398750b98c0af14eb82c78cfe92750796'
SEED = 42
LENGTH = 512
BATCH = 2
EFFECTIVE = 16
EPOCHS = 2


def split_input(raw, digest, labels, fold):
    if sha256(raw).hexdigest() != digest:
        raise ValueError('請使用本次產生的 g10_v6_train.csv 原始檔')
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    df['fold'] = df.fold.astype(int)
    if (len(df) != 2699 or not df.id.is_unique or (df == '').any().any()
            or df.prompt_id.nunique() != 150 or df.groupby('prompt_id').fold.nunique().max() != 1
            or set(df.fold) != set(range(5)) or len(set(labels)) != 18):
        raise ValueError('訓練檔或題目切分有誤')
    train, valid = df[df.fold != fold], df[df.fold == fold]
    if any(set(rows.model) != set(labels) for rows in (train, valid)):
        raise ValueError('請確認折號與類別')
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def tokenize(rows, tokenizer, labels):
    tokens = tokenizer(rows.text.tolist(), add_special_tokens=False, return_attention_mask=False)['input_ids']
    # Preserve opening and closing style when an article exceeds the token budget.
    print('超過長度上限', sum(len(t) > LENGTH for t in tokens), '/', len(tokens))
    y = pd.Index(labels).get_indexer(rows.model)
    return [(t if len(t) <= LENGTH else t[:LENGTH//2] + t[-LENGTH//2:], int(label))
            for t, label in zip(tokens, y, strict=True)]


def adapt(base):
    base.config.use_cache = False
    if next(base.parameters()).is_cuda:
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
    config = LoraConfig(task_type=TaskType.SEQ_CLS, target_modules=['q_proj', 'v_proj'],
                        r=8, lora_alpha=16, lora_dropout=.05, bias='none', modules_to_save=['score'])
    model = get_peft_model(base, config)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not (any('.score.' in n for n in trainable) and any('lora_' in n for n in trainable)
            and all('.score.' in n or 'lora_' in n for n in trainable)):
        raise RuntimeError('請檢查分類層及 LoRA 的訓練參數')
    for p in trainable.values():
        p.data = p.data.float()
    return model


def forward_batch(model, items):
    device = next(model.parameters()).device
    tokens, y = zip(*items)
    width = max(map(len, tokens))
    pad = model.config.pad_token_id
    ids = torch.tensor([t + [pad] * (width - len(t)) for t in tokens], device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(list(map(len, tokens)), device=device)[:, None]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        logits = model(input_ids=ids, attention_mask=mask.long()).logits.float()
    return logits, torch.tensor(y, device=device)


def fit(model, samples, epochs=EPOCHS):
    set_seed(SEED)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in trainable.items() if 'lora_' in n], 'lr': 1e-4},
        {'params': [p for n, p in trainable.items() if '.score.' in n], 'lr': 3e-4}
    ], weight_decay=.01)
    steps = (len(samples) + EFFECTIVE - 1) // EFFECTIVE
    rng = np.random.default_rng(SEED)
    model.train()
    start = time.monotonic()
    for epoch in range(epochs):
        order = rng.permutation(len(samples))
        total = 0.
        for step, offset in enumerate(range(0, len(samples), EFFECTIVE), 1):
            indices = order[offset:offset + EFFECTIVE]
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(indices), BATCH):
                logits, target = forward_batch(model, [samples[i] for i in indices[j:j+BATCH]])
                loss = torch.nn.functional.cross_entropy(logits, target, reduction='sum')
                (loss / len(indices)).backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 20 == 0 or step == steps:
                print(f'epoch {epoch+1}/{epochs} • {step}/{steps} • loss {float(total)/(offset+len(indices)):.4f}'
                      f' • {time.monotonic()-start:.0f} 秒', flush=True)
    optimizer.zero_grad(set_to_none=True)


@torch.inference_mode()
def predict(model, samples):
    model.eval()
    logits = torch.cat([forward_batch(model, samples[i:i+BATCH])[0].cpu()
                        for i in range(0, len(samples), BATCH)])
    if not torch.isfinite(logits).all():
        raise ValueError('分類分數異常')
    return logits.softmax(1).numpy()


def pilot(model, samples):
    # Include the longest rows for memory pressure. Restore even on a failed trial.
    initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    cuda = next(model.parameters()).is_cuda
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    longest = sorted(samples, key=lambda x: len(x[0]), reverse=True)[:EFFECTIVE]
    probe = longest + samples[:EFFECTIVE * 2]
    start = time.monotonic()
    try:
        fit(model, probe, epochs=1)
        predict(model, longest[:BATCH])
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        print(f'試跑 {elapsed:.1f} 秒，依樣本數粗估單折訓練 {elapsed*len(samples)*EPOCHS/len(probe)/60:.1f} 分鐘')
        if cuda:
            print(f'PyTorch 峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
    finally:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in initial:
                    p.copy_(initial[n])
        model.zero_grad(set_to_none=True)
        set_seed(SEED)


def export_run(folder, model, valid, probs, labels, fold, digest):
    import peft
    import transformers
    from safetensors import safe_open
    root = Path(folder) / f'g10_v6_fold{fold}'
    root.mkdir(exist_ok=False)
    model.save_pretrained(root, safe_serialization=True, save_embedding_layers=False)
    weights = root / 'adapter_model.safetensors'
    with safe_open(str(weights), framework='pt') as f:
        if not (any('.score.' in k for k in f.keys()) and any('lora_' in k for k in f.keys())):
            raise RuntimeError('匯出的權重缺少分類層或 LoRA')
    out = pd.DataFrame(probs, columns=labels)
    out.insert(0, 'id', valid.id.to_numpy())
    out.to_csv(root / 'oof.csv', index=False)
    info = dict(fold=fold, input_sha256=digest, labels=labels, base=BASE, revision=REV,
                seed=SEED, epochs=EPOCHS, max_length=LENGTH, batch=BATCH, effective=EFFECTIVE,
                torch=torch.__version__, peft=peft.__version__, transformers=transformers.__version__,
                adapter_sha256=sha256(weights.read_bytes()).hexdigest())
    (root / 'run.json').write_text(json.dumps(info, indent=2))
    archive = root.with_suffix('.zip')
    with ZipFile(archive, 'w') as z:
        for name in ['run.json', 'oof.csv', 'adapter_config.json', weights.name]:
            z.write(root / name, name)
    return archive
