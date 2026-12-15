"""Offline inference for G10. Only the Qwen2 backbone, five adapters and raw test texts enter this branch."""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear
from safetensors import safe_open


V9L_REV = 'd149729398750b98c0af14eb82c78cfe92750796'
V9L_FILE = 'g10_v9_lora5.safetensors'
# Qwen/Qwen2.5-7B base, HF LFS SHA-256 at V9L_REV. Distinguish from Instruct/Coder.
V9L_SHARDS = [
    (3945441440, 'b6d4b6e881d17e9235934419b1c17a8bb0f1108579404e0a468a6afdeae6e868'),
    (3864726352, '687e8d08dc82b5f7d69322f1d8691d49b59db9039b07e7ea71010fb6434d5274'),
    (3864726424, '32652eb23537597cca8c7a56ec85b5d5f1c7245b16269a904d57e85aa1aff30e'),
    (3556377672, 'b5a2298dddcf228129975a9a271912a9f8dc817957deecde523e3154481ec3fb'),
]


def v9l_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as src:
        for chunk in iter(lambda: src.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def v9l_base(root):
    for idx in sorted(Path(root).rglob('model.safetensors.index.json')):
        d = idx.parent
        if not all((d/f).is_file() for f in ['tokenizer.json', 'config.json']):
            continue
        cfg = json.loads((d/'config.json').read_text())
        if (cfg.get('model_type'),cfg.get('hidden_size'),cfg.get('num_hidden_layers'),
            cfg.get('vocab_size')) != ('qwen2',3584,28,152064):
            continue
        shards = [(d/f'model-{i:05d}-of-00004.safetensors', size, sha)
                  for i,(size,sha) in enumerate(V9L_SHARDS,1)]
        if not all(p.is_file() and p.stat().st_size == size for p,size,_ in shards):
            continue
        print('核對 Qwen2.5-7B 基礎權重', d, flush=True)
        if all(v9l_sha(p)==sha for p,_,sha in shards):
            return d
    raise FileNotFoundError('需加入 qwen-lm/qwen2.5/transformers/7b/1 基礎模型，請排除 Instruct、Coder 與量化版')


def v9l_read(root, expected_hash, labels):
    path = next((f for f in sorted(Path(root).rglob(V9L_FILE))
                 if f.is_file() and v9l_sha(f)==expected_hash), None)
    if path is None:
        raise FileNotFoundError('找不到與這份筆記本相符的私人輸入 '+V9L_FILE)
    with safe_open(str(path), framework='pt', device='cpu') as sf:
        meta = sf.metadata()
        if (meta.get('revision') != V9L_REV or json.loads(meta['labels'])!=list(labels)
                or meta.get('folds')!='0,1,2,3,4' or meta.get('alpha_over_rank')!='2'):
            raise ValueError('LoRA 版本、順序或參數錯誤')
        keys = set(sf.keys())
        tensors = []
        for i in range(5):
            start = f'fold{i}.'
            weights = {k[len(start):]:sf.get_tensor(k) for k in keys if k.startswith(start)}
            if len(weights)!=113:
                raise ValueError('不完整的 LoRA '+str(i))
            tensors.append(weights)
        if len(keys)!=565:
            raise ValueError('額外的權重')
    return tensors


def v9l_tokens(texts, tokenizer):
    ids = tokenizer(list(texts), add_special_tokens=False, return_attention_mask=False)['input_ids']
    if len(ids)!=len(texts) or not ids:
        raise ValueError('錯誤的測試文章筆數')
    return [(t if len(t)<=512 else t[:256]+t[-256:]) or [tokenizer.eos_token_id] for t in ids]


def v9l_delta(a, b):
    # The projection hook adds (alpha/r) * B @ A. No base parameters are changed between folds.
    def hook(_module, args, output):
        return output + 2.0 * linear(linear(args[0], a), b)
    return hook


@torch.inference_mode()
def v9l_predict(model, embedding, tokens, pad, states, n_classes, batch):
    device, dtype = model.layers[0].self_attn.q_proj.weight.device, model.layers[0].self_attn.q_proj.weight.dtype
    order = sorted(range(len(tokens)), key=lambda i: -len(tokens[i]))
    if len(states)!=5 or not order or batch<1:
        raise ValueError('需要五組分類權重及測試文字')
    total = torch.zeros(len(order), n_classes, dtype=torch.float32)
    for fold,weights in enumerate(states):
        remaining = set(weights)
        def tensor(key, shape):
            remaining.remove(key)
            value = weights[key]
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError('權重格式錯誤 '+key)
            return value.to(device=device,dtype=dtype)
        score = tensor('score.weight', (n_classes, model.config.hidden_size))
        hooks = []
        try:
            for layer,block in enumerate(model.layers):
                for proj in ('q_proj','v_proj'):
                    target = getattr(block.self_attn,proj)
                    key = f'model.layers.{layer}.self_attn.{proj}.lora_'
                    a = tensor(key+'A.weight', (8,target.in_features))
                    b = tensor(key+'B.weight', (target.out_features,8))
                    hooks.append(target.register_forward_hook(v9l_delta(a,b)))
            if remaining:
                raise ValueError('LoRA 檔案含非預期權重')
            offset = 0
            while offset < len(order):
                idx = order[offset:offset+batch]
                width = max(len(tokens[i]) for i in idx)
                ids = torch.tensor([tokens[i]+[pad]*(width-len(tokens[i])) for i in idx],dtype=torch.long)
                mask = torch.arange(width)[None,:] < torch.tensor([len(tokens[i]) for i in idx])[:,None]
                last = (torch.arange(width)[None,:] * (ids!=pad)).max(1).values
                # Keep the vocabulary matrix on CPU. Only current embeddings use GPU memory.
                def calculate():
                    out = model(inputs_embeds=embedding(ids).to(device),attention_mask=mask.long().to(device),
                                use_cache=False,return_dict=True).last_hidden_state
                    vec = out[torch.arange(len(idx),device=device),last.to(device)]
                    logits = linear(vec,score).float()
                    if not torch.isfinite(logits).all():
                        raise ValueError('7B logits 非有限值')
                    return logits.softmax(-1).cpu()
                try:
                    pred = calculate()
                except torch.cuda.OutOfMemoryError:
                    if batch==1:
                        raise
                    batch = max(1,batch//2)
                    torch.cuda.empty_cache()
                    print('7B batch size', batch, flush=True)
                    continue
                total[idx] += pred
                offset += len(idx)
                if offset%512==0 or offset==len(order):
                    print(f'LoRA fold {fold}: {offset}/{len(order)}',flush=True)
        finally:
            for hook in hooks:
                hook.remove()
    return total.numpy()/len(states)


def v9l_run(texts, labels, root, fingerprint):
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('請在 Kaggle 選 GPU 加速器，並關閉 Internet')
    started = time.monotonic()
    states = v9l_read(root,fingerprint,labels)
    base = v9l_base(root)
    kw = dict(local_files_only=True,trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(base),**kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = v9l_tokens(texts,tokenizer)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # AutoModel does not load the language model head. The training classification head is in each adapter.
    model = AutoModel.from_pretrained(str(base),use_safetensors=True,torch_dtype=dtype,
                                      attn_implementation='sdpa',**kw).eval().requires_grad_(False)
    embedding = model.get_input_embeddings()
    model.set_input_embeddings(torch.nn.Identity())
    device = max(range(torch.cuda.device_count()),key=lambda k:torch.cuda.mem_get_info(k)[0])
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
        model.to(device=f'cuda:{device}')
        free = torch.cuda.mem_get_info(device)[0]/2**30
        batch = 8 if free>3 else 4 if free>1.1 else 1
        print('7B',dtype,'GPU',device,'free GiB',round(free,2),'batch',batch,flush=True)
        probs = v9l_predict(model,embedding,tokens,tokenizer.pad_token_id,states,len(labels),batch)
        del model,embedding,states
        gc.collect()
        torch.cuda.empty_cache()
    return probs,dict(folds=5,weight=.2,base_revision=V9L_REV,dtype=str(dtype),
                      adapters_sha256=fingerprint,seconds=round(time.monotonic()-started,2))


def v9l_mix(word, lora):
    if word.shape!=lora.shape or word.ndim!=2 or word.shape[1]!=18:
        raise ValueError('V9 與 LoRA 的機率維度不符')
    for p in (word,lora):
        if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1.e-5):
            raise ValueError('無效的分類機率')
    return .8*word+.2*lora
