"""Offline Qwen2.5-1.5B inference. Only article text enters the tokenizer."""
import json
from pathlib import Path
import numpy as np
import torch


@torch.inference_mode()
def token_statistics(logits, ids, mask):
    stats = []
    for row in range(len(ids)):
        n = int(mask[row].sum()) - 1
        if n < 1:
            raise ValueError('文章至少需要兩個 token')
        parts = []
        for i in range(0, n, 32):
            end = min(n, i + 32)
            lp = logits[row, i:end].float().log_softmax(-1)
            target = ids[row, i+1:end+1, None]
            loss = -lp.gather(1, target).squeeze(1)
            entropy = -(lp.exp() * lp).sum(1)
            top = lp.topk(10, dim=1).indices == target
            parts.append(torch.stack((loss, entropy, top[:,0].float(), top.any(1).float()), 1))
        loss, entropy, one, ten = torch.cat(parts).T
        stats.append(torch.stack((loss.mean(), loss.std(unbiased=False), loss.quantile(.9),
                                  entropy.mean(), one.mean(), ten.mean())))
    result = torch.stack(stats).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('模型輸出有非有限值')
    return result


def locate_qwen(root):
    root = Path(root)
    for cfg in sorted(root.rglob('config.json')):
        if not all((cfg.parent / f).is_file() for f in ('tokenizer.json','model.safetensors')):
            continue
        c = json.loads(cfg.read_text())
        if (c.get('model_type'), c.get('hidden_size'), c.get('num_hidden_layers'),
            c.get('vocab_size')) == ('qwen2', 1536, 28, 151936):
            if 'instruct' in str(cfg.parent).lower() or 'coder' in str(cfg.parent).lower():
                continue
            return cfg.parent
    raise FileNotFoundError('請加入 qwen-lm/qwen2.5/transformers/1.5b/1 基礎模型')


@torch.inference_mode()
def extract_qwen(texts, tokenizer, model, device, batch_size):
    tokens = tokenizer(list(texts), truncation=True, max_length=512, add_special_tokens=False,
                       return_attention_mask=False)['input_ids']
    # Empty/one-token rows have no next-token target. Impute from training data later.
    out = np.full((len(texts), 6), np.nan, dtype=np.float32)
    order = sorted((i for i,s in enumerate(tokens) if len(s)>1), key=lambda i:len(tokens[i]))
    for offset in range(0, len(order), batch_size):
        idx = order[offset:offset+batch_size]
        width = max(len(tokens[i]) for i in idx)
        ids = torch.full((len(idx), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j,i in enumerate(idx):
            n = len(tokens[i])
            ids[j,:n] = torch.tensor(tokens[i])
            mask[j,:n] = 1
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        out[idx] = token_statistics(logits, ids, mask)
        del logits
        if offset % 500 == 0:
            print('Qwen', offset + len(idx), '/', len(order), flush=True)
    return out


def run_qwen(train_texts, test_texts, root):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    directory = locate_qwen(root)
    print('Qwen', directory)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == 'cuda' else torch.float32
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), **opts)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(directory), torch_dtype=dtype,
                                                use_safetensors=True, **opts).eval().to(device)
    model.requires_grad_(False)
    batch = 4 if device == 'cuda' else 1
    all_stats = extract_qwen(list(train_texts)+list(test_texts), tokenizer, model, device, batch)
    med = np.nanmedian(all_stats[:len(train_texts)], axis=0)
    missing = np.isnan(all_stats).all(axis=1)
    all_stats[missing] = med
    if not np.isfinite(all_stats).all():
        raise ValueError('無效的 Qwen 特徵')
    return all_stats, dict(device=device, dtype=str(dtype), imputed=int(missing.sum()), batch=batch)
