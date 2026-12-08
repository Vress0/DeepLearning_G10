"""
stylo_kit.experiment — 「Transformer」vs「Transformer + Stylometric」對照實驗執行器（凍結 embedding 協定）

適用情境：D 組已能對 2,699 篇訓練文章產生固定的文章向量（embeddings.npy）。
每個外層 fold（與 CP2 相同的 5-Fold GroupKFold）中：
1. `StyloFeaturizer` 只用外層訓練集 fit。
2. 外層訓練集再依 prompt 切出 early-stopping 集（`cv.early_stopping_split`）；模型只用其餘部分更新權重。
3. T0（mode="none"）與 T1（mode="concat"）使用**完全相同**的資料切分、隨機種子、超參數與訓練步驟，只差文體分支。
4. 每個條件訓練多個 seed，外層驗證集的主要指標是「seed 平均機率」（ensemble）的 Balanced Accuracy；各 seed 也分別記錄。
5. 外層驗證集只在訓練結束後預測一次，不參與 early stopping 或任何選擇。

若 D 組是端到端 fine-tuning（例如 LoRA），請改用 `cv.iter_fold_splits` + `metrics.ResultCollector`
在自己的訓練迴圈中套用同樣的規則（範例見 INTEGRATION_GUIDE_for_D.md）。
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from .cv import iter_fold_splits
from .featurizer import StyloFeaturizer
from .metrics import MODEL_ORDER, ResultCollector, decode_labels, encode_labels
from .torch_fusion import FusionHead
from sklearn.metrics import balanced_accuracy_score

CONDITIONS = {"T0_transformer": "none", "T1_transformer_stylo": "concat"}


@dataclass
class HeadTrainConfig:
    """事前固定的超參數（兩個條件共用；不可依外層驗證分數調整）。"""
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    dropout: float = 0.1
    stylo_hidden: int = 64
    modality_dropout: float = 0.0
    seeds: tuple = (0, 1, 2)
    es_splits: int = 5
    feature_set: str = "all"
    device: str = "cpu"
    conditions: dict = field(default_factory=lambda: dict(CONDITIONS))


def _batches(n, bs, gen):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


@torch.no_grad()
def predict_proba(model: nn.Module, emb: np.ndarray, stylo: np.ndarray | None, device="cpu", bs=512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(emb), bs):
        e = torch.as_tensor(emb[i:i + bs], dtype=torch.float32, device=device)
        s = None if stylo is None else torch.as_tensor(stylo[i:i + bs], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(e, s), dim=-1).cpu().numpy())
    return np.concatenate(out)


def train_head(mode: str, emb_fit, s_fit, y_fit, emb_es, s_es, y_es, cfg: HeadTrainConfig, seed: int):
    """訓練一個 FusionHead；early stopping 只看 early-stopping 集（外層訓練集的一部分）的 BA。"""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = cfg.device
    model = FusionHead(emb_fit.shape[1], len(MODEL_ORDER), stylo_dim=0 if mode == "none" else s_fit.shape[1],
                       mode=mode, stylo_hidden=cfg.stylo_hidden, dropout=cfg.dropout,
                       modality_dropout=cfg.modality_dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    E = torch.as_tensor(emb_fit, dtype=torch.float32, device=dev)
    S = None if mode == "none" else torch.as_tensor(s_fit, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(y_fit, dtype=torch.long, device=dev)
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for b in _batches(len(Y), cfg.batch_size, gen):
            b = b.to(dev)
            logits = model(E[b], None if S is None else S[b])
            loss = loss_fn(logits, Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = predict_proba(model, emb_es, None if mode == "none" else s_es, dev)
        es_ba = balanced_accuracy_score(y_es, p.argmax(1))
        if es_ba > best + 1e-9:
            best, best_state, best_epoch, bad = es_ba, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, best


def run_frozen_embedding_comparison(embeddings: np.ndarray, raw_stylo: pd.DataFrame, y_names, groups, fold,
                                    cfg: HeadTrainConfig | None = None, log=print, split_hook=None) -> ResultCollector:
    """執行 T0／T1（及 cfg.conditions 中的其他條件）。回傳 ResultCollector（含各 seed 與 ensemble 的結果）。

    embeddings : (N, d) float，列順序必須與 y_names／groups／raw_stylo 相同
    raw_stylo  : featurizer.extract_raw(texts) 的輸出（無狀態，可以事先對全部文章計算）
    split_hook : 測試用，每個 fold 呼叫 split_hook(split, featurizer)
    """
    cfg = cfg or HeadTrainConfig()
    embeddings = np.asarray(embeddings, dtype=np.float32)
    y_names, groups, fold = np.asarray(y_names), np.asarray(groups), np.asarray(fold)
    n = len(y_names)
    if embeddings.ndim != 2 or embeddings.shape[0] != n or len(raw_stylo) != n or len(groups) != n or len(fold) != n:
        raise ValueError("embeddings／raw_stylo／y／groups／fold 的列數必須相同")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings 含 NaN 或 inf")
    y = encode_labels(y_names)
    rc = ResultCollector(y_names, groups)
    for split in iter_fold_splits(groups, fold, cfg.es_splits):
        t0 = time.time()
        fz = StyloFeaturizer(cfg.feature_set).fit(raw_stylo.iloc[split.train_idx])     # 只用外層訓練集
        if split_hook is not None:
            split_hook(split, fz)
        S = fz.transform(raw_stylo)                                                    # 每列只用訓練折統計量轉換
        for cond, mode in cfg.conditions.items():
            probs = []
            for seed in cfg.seeds:
                model, ep, es_ba = train_head(mode, embeddings[split.fit_idx], S[split.fit_idx], y[split.fit_idx],
                                              embeddings[split.es_idx], S[split.es_idx], y[split.es_idx], cfg, seed)
                p = predict_proba(model, embeddings[split.val_idx], None if mode == "none" else S[split.val_idx], cfg.device)
                probs.append(p)
                rc.add(cond, split.fold, split.val_idx, decode_labels(p.argmax(1)), seed=seed, best_epoch=ep,
                       es_balanced_accuracy=es_ba, n_params=sum(q.numel() for q in model.parameters()))
            rc.add(cond, split.fold, split.val_idx, decode_labels(np.mean(probs, 0).argmax(1)), seed="ensemble",
                   n_seeds=len(cfg.seeds), stylo_dim=fz.n_features_out_)
        log(f"fold {split.fold}: " + "  ".join(
            f"{c}={r['balanced_accuracy']:.4f}" for c in cfg.conditions
            for r in [x for x in rc.rows if x['condition'] == c and x['fold'] == split.fold and x['seed'] == 'ensemble']
        ) + f"（{time.time() - t0:.0f} 秒）")
    rc.config = asdict(cfg)
    return rc
