"""
tf_fusion.py — Checkpoint 2 延伸：凍結 Transformer embedding × 文體特徵 融合實驗

重用 Integration Kit（唯讀 import，不修改）：
- stylo_kit.StyloFeaturizer、extract_raw         文體特徵（fold-safe 標準化）
- stylo_kit.torch_fusion.FusionHead              分類頭（mode="none" / "concat"）
- stylo_kit.experiment.train_head／predict_proba  與設計文件相同的訓練程序（early stopping 只看 es_idx）
- stylo_kit.cv.iter_fold_splits、metrics.ResultCollector

本模組只新增：
1. 凍結 encoder 的文章 embedding 擷取（mean pooling；超過長度上限時以重疊視窗切段）。
2. 每個條件可以使用不同的文體特徵集合（T1＝122 個、T2＝CP1 的 94 個）。
3. tokenizer 字形檢查、encoder 權重指紋（證明沒有被更新）。
"""
from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True                                     # 不在 Integration Kit 資料夾產生 __pycache__
KIT = Path(__file__).resolve().parents[1] / "C_integration_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from stylo_kit import StyloFeaturizer, decode_labels, encode_labels   # noqa: E402
from stylo_kit.cv import iter_fold_splits                              # noqa: E402
from stylo_kit.experiment import HeadTrainConfig, predict_proba, train_head   # noqa: E402
from stylo_kit.metrics import ResultCollector                          # noqa: E402

GLYPH_PAIRS = [("don't", "don’t", "直撇號 vs 彎撇號"), ('"x"', "“x”", "直雙引號 vs 彎雙引號"),
               ("a-b", "a—b", "hyphen vs em dash"), ("a-b", "a–b", "hyphen vs en dash"),
               ("a—b", "a – b", "緊貼 vs 空白 dash"), ("x — y", "x—y", "空白 vs 緊貼 em dash")]

# 實驗條件：名稱 → (FusionHead mode, StyloFeaturizer feature_set)
CONDITIONS = {
    "T0_transformer": ("none", None),
    "T1_transformer_stylo122": ("concat", "all"),
    "T2_transformer_stylo94": ("concat", "cp1"),
}


# ---------------------------------------------------------------------------
# tokenizer 檢查
# ---------------------------------------------------------------------------
def tokenizer_glyph_report(tok) -> pd.DataFrame:
    rows = []
    for a, b, desc in GLYPH_PAIRS:
        ia, ib = tok(a, add_special_tokens=False)["input_ids"], tok(b, add_special_tokens=False)["input_ids"]
        rows.append({"檢查": desc, "A": a, "B": b, "A_tokens": tok.convert_ids_to_tokens(ia),
                     "B_tokens": tok.convert_ids_to_tokens(ib), "token_ids_identical": ia == ib,
                     "contains_unk": tok.unk_token_id in ia + ib})
    return pd.DataFrame(rows)


def token_length_report(tok, texts, max_length: int) -> tuple[pd.DataFrame, np.ndarray]:
    ids = tok(list(texts), add_special_tokens=True, truncation=False)["input_ids"]
    L = np.array([len(x) for x in ids])
    roundtrip = np.mean([tok.decode(x, skip_special_tokens=True) == t for x, t in zip(ids, texts)])
    rep = pd.DataFrame([{"n_docs": len(L), "mean_tokens": L.mean(), "median": np.median(L), "p95": np.percentile(L, 95),
                         "p99": np.percentile(L, 99), "max": L.max(), "max_length": max_length,
                         "n_truncated_if_single_window": int((L > max_length).sum()),
                         "share_truncated": float((L > max_length).mean()), "decode_roundtrip_exact": roundtrip}])
    return rep, L


# ---------------------------------------------------------------------------
# 凍結 encoder embedding
# ---------------------------------------------------------------------------
def param_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_frozen_encoder(name: str, revision: str, device: str = "cpu"):
    """載入預訓練 encoder（不含隨機初始化的 pooler），關閉梯度、設為 eval。"""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision, add_pooling_layer=False).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


@torch.no_grad()
def embed_texts(texts, tok, model, device="cpu", batch_size=32, max_length=512, stride=128):
    """mean pooling（attention mask 加權，包含 <s> 與 </s>）。超過 max_length 的文章切成重疊視窗後平均
    （本資料沒有文章超過上限，這個分支只是保險；回傳每篇使用的視窗數）。"""
    model.eval()
    texts = list(texts)
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    n_windows = np.ones(len(texts), dtype=int)
    lengths = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
    order = np.argsort(lengths)                                    # 依長度排序以減少 padding
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch = [texts[j] for j in idx]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_overflowing_tokens=True,
                  stride=stride, return_tensors="pt")
        mapping = enc.pop("overflow_to_sample_mapping").numpy()
        enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = ((h * m).sum(1) / m.sum(1).clamp_min(1.0)).float().cpu().numpy()
        for local in range(len(idx)):
            rows = np.where(mapping == local)[0]
            out[idx[local]] = pooled[rows].mean(0)
            n_windows[idx[local]] = len(rows)
    return out, n_windows


# ---------------------------------------------------------------------------
# T0／T1／T2 對照實驗（重用 Integration Kit 的訓練程序）
# ---------------------------------------------------------------------------
def run_conditions(embeddings, raw_stylo, y_names, groups, fold, cfg: HeadTrainConfig,
                   conditions: dict = CONDITIONS, split_hook=None, log=print, folds_to_run=None):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    y_names, groups, fold = np.asarray(y_names), np.asarray(groups), np.asarray(fold)
    n = len(y_names)
    assert embeddings.shape[0] == n == len(raw_stylo) == len(groups) == len(fold)
    assert np.isfinite(embeddings).all()
    y = encode_labels(y_names)
    rc = ResultCollector(y_names, groups)
    timing = []
    for split in iter_fold_splits(groups, fold, cfg.es_splits):
        if folds_to_run is not None and split.fold not in folds_to_run:
            continue
        t_fold = time.time()
        fz = {fs: StyloFeaturizer(fs).fit(raw_stylo.iloc[split.train_idx])        # 只用外層訓練集
              for fs in {c[1] for c in conditions.values() if c[1]}}
        if split_hook is not None:
            split_hook(split, fz)
        S = {fs: f.transform(raw_stylo) for fs, f in fz.items()}
        for cond, (mode, fs) in conditions.items():
            s_all = S[fs] if fs else np.zeros((n, 1), np.float32)
            probs = []
            for seed in cfg.seeds:
                t0 = time.time()
                model, ep, es_ba = train_head(mode, embeddings[split.fit_idx], s_all[split.fit_idx], y[split.fit_idx],
                                              embeddings[split.es_idx], s_all[split.es_idx], y[split.es_idx], cfg, seed)
                p = predict_proba(model, embeddings[split.val_idx], None if mode == "none" else s_all[split.val_idx],
                                  cfg.device)
                probs.append(p)
                rc.add(cond, split.fold, split.val_idx, decode_labels(p.argmax(1)), seed=seed, best_epoch=ep,
                       es_balanced_accuracy=es_ba, n_params=sum(q.numel() for q in model.parameters()),
                       stylo_dim=0 if mode == "none" else s_all.shape[1], train_seconds=time.time() - t0)
                timing.append({"condition": cond, "fold": split.fold, "seed": seed, "seconds": time.time() - t0,
                               "best_epoch": ep})
            P = np.mean(probs, 0)
            rc.add(cond, split.fold, split.val_idx, decode_labels(P.argmax(1)), seed="ensemble", n_seeds=len(cfg.seeds))
            rc.proba = getattr(rc, "proba", {})
            rc.proba.setdefault(cond, np.full((n, P.shape[1]), np.nan, dtype=np.float32))[split.val_idx] = P
        log(f"fold {split.fold}: " + "  ".join(
            f"{c}={r['balanced_accuracy']:.4f}" for c in conditions
            for r in rc.rows if r["condition"] == c and r["fold"] == split.fold and r["seed"] == "ensemble")
            + f"（{time.time() - t_fold:.0f} 秒）")
    rc.config = {**asdict(cfg), "conditions": {k: list(v) for k, v in conditions.items()}}
    rc.timing = pd.DataFrame(timing)
    return rc
