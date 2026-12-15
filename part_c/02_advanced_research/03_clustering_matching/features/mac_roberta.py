"""Local, offline, prompt-disjoint RoBERTa fine-tuning on Apple Silicon."""
import argparse
import json
import math
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score

from evaluate import ROOT, load_s3
from simulate_submission import ASSETS

MODEL = ASSETS / 'roberta-base'
OUT = ROOT / 'local/mac_roberta'
SEED = 414
EPOCHS = 3
# Roughly constant token budget for long texts. Include all official training tokens.
BUCKETS = ((128, 32), (224, 20), (320, 14), (400, 10), (512, 8))


def split(data, fold):
    valid = data.fold.eq(fold)
    train, test = data[~valid], data[valid]
    if (test.empty or not data.id.is_unique or data.isna().any().any()
            or not set(train.prompt_id).isdisjoint(test.prompt_id)
            or set(train.model) != set(test.model)):
        raise ValueError('Invalid prompt split, IDs or class support')
    return train.index.to_numpy(), test.index.to_numpy()


def batches(tokens, indices, pad, rng=None):
    lengths = np.array([len(row) for row in tokens])
    if lengths[indices].min() < 3 or lengths[indices].max() > BUCKETS[-1][0]:
        raise ValueError('Expected 1–510 body tokens per row')
    plans = []
    low = 0
    for width, size in BUCKETS:
        idx = indices[(lengths[indices] > low) & (lengths[indices] <= width)]
        if rng is not None:
            rng.shuffle(idx)
        for start in range(0,len(idx),size):
            plans.append((idx[start:start+size], width))
        low = width
    if rng is not None:
        rng.shuffle(plans)
    for idx, width in plans:
        ids = np.full((len(idx),width),pad,dtype=np.int64)
        for i, row in enumerate(idx):
            ids[i,:lengths[row]] = tokens[row]
        yield idx, torch.from_numpy(ids), torch.from_numpy(ids != pad)


def pool(hidden, mask):
    # Exclude RoBERTa's start and end markers as well as padding.
    positions = torch.arange(mask.shape[1], device=mask.device)[None,:]
    keep = (mask & (positions > 0) & (positions < mask.sum(1,keepdim=True)-1))
    w = keep[...,None].float()
    h = hidden.float()
    n = w.sum(1).clamp_min(1.)
    avg = (h*w).sum(1)/n
    var = (h.square()*w).sum(1)/n-avg.square()
    return torch.cat((avg, var.clamp_min(1e-6).sqrt()),1)


class WriterModel(nn.Module):
    def __init__(self, n_labels):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(str(MODEL), local_files_only=True,
            add_pooling_layer=False, use_safetensors=True)
        self.encoder.embeddings.requires_grad_(False)
        h = self.encoder.config.hidden_size * 2
        self.head = nn.Sequential(nn.LayerNorm(h),nn.Dropout(.15),nn.Linear(h,n_labels))

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.head(pool(h,mask)).float()


def lr_scale(step, steps):
    warm = max(1,round(steps*.08))
    if step <= warm:
        return step/warm
    return .1 + .9*(steps-step)/(steps-warm)


def signature(data, labels):
    digest = sha256(Path(__file__).read_bytes())
    digest.update(data.to_csv(index=False).encode())
    digest.update(json.dumps(list(labels)).encode())
    for path in sorted(MODEL.iterdir()):
        if path.suffix in ('.json','.safetensors','.txt'):
            with path.open('rb') as f:
                for chunk in iter(lambda:f.read(2**20), b''):
                    digest.update(chunk)
    return digest.hexdigest()


def train_fold(data, labels, tokens, pad, fold, key):
    start = time.monotonic()
    tr, va = split(data,fold)
    path = OUT / f'fold{fold}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as cached:
            if cached['key'].item() != key:
                raise RuntimeError(f'Incompatible cache: archive {path} before rerunning')
            check_oof(cached,fold,data,labels,key)
        print('Reusing completed fold',fold,flush=True)
        return
    rng = np.random.default_rng(SEED+fold)
    torch.manual_seed(SEED+fold)
    y = pd.Index(labels).get_indexer(data.model)
    model = WriterModel(len(labels)).to('mps')
    block = model.encoder.encoder.layer[0].attention.self.query.weight
    last = model.head[-1].weight
    before = [p.detach().clone() for p in (block,last)]
    rates = (3e-5, 1e-3)
    opt = torch.optim.AdamW([{'params':model.encoder.encoder.parameters()},
                             {'params':model.head.parameters()}], weight_decay=.01, foreach=False)
    n_steps = sum(1 for _ in batches(tokens,tr,pad))
    steps = EPOCHS*n_steps
    step = 0
    print(f'fold={fold} train={len(tr)} held_out={len(va)} batches/epoch={n_steps} '
          f'device={block.device} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}',flush=True)
    for epoch in range(1,EPOCHS+1):
        model.train()
        losses = []
        for i,(idx,ids,mask) in enumerate(batches(tokens,tr,pad,rng),1):
            step += 1
            for group, rate in zip(opt.param_groups,rates):
                group['lr'] = rate*lr_scale(step,steps)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('mps',dtype=torch.bfloat16):
                z = model(ids.to('mps'),mask.to('mps'))
            loss = nn.functional.cross_entropy(z,torch.tensor(y[idx],device='mps'))
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(float(loss.detach())*len(idx))
            if i == 1 or i%20 == 0 or i == n_steps:
                if not math.isfinite(float(norm)) or not math.isfinite(sum(losses)):
                    raise FloatingPointError('non-finite gradient or loss')
                print(f'fold={fold} epoch={epoch}/{EPOCHS} batch={i}/{n_steps} '
                      f'loss={float(loss.detach()):.4f} grad={float(norm):.3f} '
                      f'Metal={torch.mps.driver_allocated_memory()/2**30:.2f} GiB '
                      f'elapsed={time.monotonic()-start:.1f}s',flush=True)
        print(f'train CE={sum(losses)/len(tr):.5f}',flush=True)

    del opt
    changes = [float((p.detach()-p0).abs().max()) for p,p0 in zip((block,last),before)]
    if not all(math.isfinite(d) and d>0 for d in changes):
        raise RuntimeError('Encoder or head did not update')
    print('max weight change (encoder, head)',changes,flush=True)
    model.eval()
    logits = np.full((len(data),len(labels)),np.nan,dtype=np.float32)
    with torch.inference_mode(), torch.autocast('mps',dtype=torch.bfloat16):
        for idx,ids,mask in batches(tokens,va,pad):
            logits[idx] = model(ids.to('mps'),mask.to('mps')).cpu().numpy()
    record = dict(key=key,fold=fold,ids=data.id.iloc[va].to_numpy(str),
                  labels=np.asarray(labels,dtype=str),logits=logits[va],
                  changes=changes,seconds=time.monotonic()-start)
    check_oof(record,fold,data,labels,key)
    temp = path.with_suffix('.partial.npz')
    np.savez_compressed(temp,**record)
    temp.replace(path)
    ba = balanced_accuracy_score(y[va],logits[va].argmax(1))
    print(f'Completed fold={fold} held-out BA={ba:.5f}, seconds={record["seconds"]:.1f}',flush=True)


def check_oof(record,fold,data,labels,key):
    _, va = split(data,fold)
    logits = record['logits']
    if (str(record['key']) != key or int(record['fold']) != fold
            or not np.array_equal(record['ids'],data.id.iloc[va].to_numpy(str))
            or not np.array_equal(record['labels'],labels)
            or logits.shape != (len(va),len(labels)) or not np.isfinite(logits).all()):
        raise ValueError('OOF metadata or predictions do not match')


def main():
    import fcntl
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',type=int,choices=range(5))
    args = parser.parse_args()
    if not torch.backends.mps.is_available() or os.getenv('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise SystemExit('Use run_mps.command with MPS and CPU fallback disabled')
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'train.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        data,labels,_ = load_s3()
        key = signature(data,labels)
        tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
        tokens = tok(data.text.tolist(),truncation=False,return_attention_mask=False)['input_ids']
        print('PyTorch',torch.__version__,'signature',key,'max tokens',max(map(len,tokens)),flush=True)
        for fold in (range(5) if args.fold is None else [args.fold]):
            train_fold(data,labels,tokens,tok.pad_token_id,fold,key)
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
