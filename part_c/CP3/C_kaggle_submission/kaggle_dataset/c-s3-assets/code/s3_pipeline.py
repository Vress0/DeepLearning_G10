"""
s3_pipeline.py — 本階段推薦模型 S3（等權重 Soft Voting）的最終訓練與推論

S3 = 0.5 × P(S1) + 0.5 × P(S2)
  S1：Word 1–2 + Char 1–5 TF-IDF + 122 個文體特徵 + Logistic Regression（＝CP2 E4）
      C 以完整訓練集上的 GroupKFold(3, shuffle=True, random_state=42)（依 prompt_id）選擇，
      選法與 CP2 每個外層 fold 的內層選法完全相同（同一個 C_GRID、同分取較小的 C）。
  S2：凍結 roberta-base mean pooling embedding + 122 個文體特徵 + FusionHead（＝Transformer fusion T1）
      StyloFeaturizer 只在訓練集 fit；early stopping 集＝訓練集內 GroupKFold(5) 的第一個切分（依 prompt_id）；
      seed 0／1／2 的機率平均。

設計原則
- 所有需要學習的統計量（TF-IDF 詞彙與 IDF、文體標準化、LR、分類頭）只用訓練資料 fit；測試資料只做 transform。
- 不使用 model／prompt_id／id 作為特徵（prompt_id 只用於訓練集內的分組切分）。
- 重用已驗證的程式（逐字複製，SHA-256 列在 MANIFEST.sha256）：
    cp2_experiments.py、stylo_features.py ← C_checkpoint2_feature_engineering
    stylo_kit/                           ← C_integration_kit（stylo_kit 1.0.0）
  embed_texts() 與 C_transformer_fusion/tf_fusion.py 的同名函式逐行相同。
- 不需要網路：encoder 與 tokenizer 從本資料集的 roberta-base/ 載入（local_files_only）。
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import torch                                                         # noqa: E402
from joblib import Parallel, delayed                                 # noqa: E402
from sklearn.linear_model import LogisticRegression                  # noqa: E402
from sklearn.metrics import balanced_accuracy_score                  # noqa: E402

# NLTK punkt_tab：先指向附加資料集內的模型。CP2 的 stylo_features 在 import 時會切一次句子，
# 若找不到模型會嘗試從網路下載（Kaggle 評分時沒有網路）；放在 nltk.data.path 後即可離線找到。
import nltk                                                          # noqa: E402
PUNKT_DIR = HERE / "stylo_kit" / "nltk_data"
if str(PUNKT_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(PUNKT_DIR))
nltk.data.find("tokenizers/punkt_tab/english/")                     # 找不到就立刻報錯（不下載）

import cp2_experiments as XP                                         # noqa: E402
from stylo_kit import MODEL_ORDER, StyloFeaturizer                   # noqa: E402
from stylo_kit.cv import early_stopping_split                        # noqa: E402
from stylo_kit.experiment import HeadTrainConfig, predict_proba, train_head   # noqa: E402

PIPELINE_VERSION = "1.0.0"
S1_SPEC = XP.ExpSpec("E4", "Word + Char + 文體（S1）", word=True, char=True, stylo="all")
S2_CFG = HeadTrainConfig()                     # lr 1e-3、wd 1e-2、batch 64、≤200 epoch、patience 20、seed 0/1/2、CPU
W_S1 = 0.5                                     # S3：等權重（事前固定，不在任何資料上調整）

# roberta-base（Hugging Face，revision e2da8e2f811d1448a5b465c236feacd80ffbac7b，MIT License）
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
ROBERTA_SHA256 = {
    "config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
}
# Transformer fusion 實驗中，以同一 revision 載入（add_pooling_layer=False）後的參數指紋前 16 碼
ROBERTA_PARAM_FINGERPRINT_PREFIX = "5992506bf467fea4"


# ---------------------------------------------------------------------------
# 完整性
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def verify_manifest(root: str | Path, manifest: str = "MANIFEST.sha256") -> pd.DataFrame:
    """比對資料集內每個檔案的 SHA-256 與 MANIFEST；回傳逐檔結果。"""
    root = Path(root)
    rows = []
    for line in (root / manifest).read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        p = root / rel
        actual = sha256_file(p) if p.exists() else None
        rows.append({"file": rel, "expected": digest, "actual": actual, "ok": actual == digest})
    return pd.DataFrame(rows)


def unlisted_files(root: str | Path, manifest: str = "MANIFEST.sha256",
                   ignore=("MANIFEST.sha256", "dataset-metadata.json")) -> list[str]:
    """資料集中沒有列在 MANIFEST 的檔案（例如執行時意外寫入的檔案）。"""
    root = Path(root)
    listed = {line.split(maxsplit=1)[1] for line in (root / manifest).read_text().splitlines() if line.strip()}
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and str(p.relative_to(root)) not in listed and p.name not in ignore
                  and p.name != ".DS_Store")


def param_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 凍結 encoder 與 embedding
# ---------------------------------------------------------------------------
def load_encoder(model_dir: str | Path, device: str = "cpu"):
    """從本機資料夾載入 roberta-base（不連網、不含隨機初始化的 pooler），凍結並設為 eval。"""
    from transformers import AutoModel, AutoTokenizer
    model_dir = Path(model_dir)
    bad = {f: sha256_file(model_dir / f) for f in ROBERTA_SHA256 if sha256_file(model_dir / f) != ROBERTA_SHA256[f]}
    if bad:
        raise RuntimeError(f"roberta-base 檔案的 SHA-256 不符：{sorted(bad)}")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, add_pooling_layer=False).to(device).eval()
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
# S1：TF-IDF＋文體＋LR
# ---------------------------------------------------------------------------
def _reorder(proba, classes):
    return proba[:, [list(classes).index(m) for m in MODEL_ORDER]]


def _inner_split_scores(texts, F, y, groups, itr, iva, c_grid):
    Xa, Xb, _ = XP.build_matrices(S1_SPEC, texts, F, y, groups, itr, iva)
    return {C: balanced_accuracy_score(y[iva], XP._fit_predict(S1_SPEC, C, Xa, y[itr], Xb)[1]) for C in c_grid}


def select_C_s1(texts, F, y, groups, n_jobs: int = 3, c_grid=None):
    """在（完整）訓練集上以 GroupKFold(3)（依 prompt）選 C；與 CP2 run_outer_fold 的內層選法相同。"""
    c_grid = list(c_grid or XP.C_GRID)
    texts, y, groups = np.asarray(texts, dtype=object), np.asarray(y), np.asarray(groups)
    splits = XP.inner_splits(groups)
    for a, b in splits:
        assert not set(groups[a]) & set(groups[b])
    per = Parallel(n_jobs=n_jobs)(delayed(_inner_split_scores)(texts, F, y, groups, a, b, c_grid) for a, b in splits)
    scores = {C: float(np.mean([p[C] for p in per])) for C in c_grid}
    best_C = max(c_grid, key=lambda C: (scores[C], -C))          # 同分取較強正則化（較小的 C）
    return best_C, scores


def fit_predict_s1(texts_tr, F_tr, y_tr, texts_te, F_te, C):
    """只在訓練列 fit（TF-IDF、文體標準化、LR），回傳測試列機率（MODEL_ORDER 欄位順序）與紀錄。"""
    n_tr, n_te = len(texts_tr), len(texts_te)
    texts = np.concatenate([np.asarray(texts_tr, dtype=object), np.asarray(texts_te, dtype=object)])
    F = pd.concat([F_tr, F_te], axis=0, ignore_index=True)
    y = np.concatenate([np.asarray(y_tr, dtype=object), np.full(n_te, None, dtype=object)])   # 測試列沒有標籤
    groups = np.zeros(n_tr + n_te, dtype=int)                    # stylo="all" 不使用 groups
    tr, te = np.arange(n_tr), np.arange(n_tr, n_tr + n_te)
    Xtr, Xte, info = XP.build_matrices(S1_SPEC, texts, F, y, groups, tr, te)
    clf = LogisticRegression(C=C, **XP.LR_PARAMS).fit(Xtr, np.asarray(y_tr))
    blk = info.pop("stylo_block")
    info.update({"C": C, "n_features": Xtr.shape[1], "n_iter": int(clf.n_iter_[0]), "n_fit_rows": Xtr.shape[0],
                 "n_stylo_cols": len(blk.keep_cols)})
    return _reorder(clf.predict_proba(Xte), clf.classes_), {"clf": clf, "stylo_block": blk, **info}


# ---------------------------------------------------------------------------
# S2：RoBERTa＋文體＋FusionHead
# ---------------------------------------------------------------------------
def fit_predict_s2(emb_tr, raw_tr, y_ids_tr, groups_tr, emb_te, raw_te, cfg: HeadTrainConfig = S2_CFG):
    """StyloFeaturizer 只在訓練列 fit；early stopping 集在訓練列內依 prompt 切；3 seed 平均。"""
    fz = StyloFeaturizer(cfg.feature_set).fit(raw_tr)
    S_tr, S_te = fz.transform(raw_tr), fz.transform(raw_te)
    fit_pos, es_pos = early_stopping_split(np.asarray(groups_tr), n_splits=cfg.es_splits)
    assert not set(np.asarray(groups_tr)[fit_pos]) & set(np.asarray(groups_tr)[es_pos])
    probs, epochs, es_ba, heads = [], [], [], []
    for seed in cfg.seeds:
        m, ep, ba = train_head("concat", emb_tr[fit_pos], S_tr[fit_pos], y_ids_tr[fit_pos],
                               emb_tr[es_pos], S_tr[es_pos], y_ids_tr[es_pos], cfg, seed)
        probs.append(predict_proba(m, emb_te, S_te, cfg.device))
        epochs.append(int(ep)); es_ba.append(float(ba)); heads.append(m)
    info = {"featurizer": fz, "featurizer_rows": int(fz.n_fit_samples_), "stylo_dims": int(S_tr.shape[1]),
            "n_fit": int(len(fit_pos)), "n_es": int(len(es_pos)), "best_epochs": epochs, "es_ba": es_ba,
            "heads": heads}
    return np.mean(probs, 0), info


# ---------------------------------------------------------------------------
# S3
# ---------------------------------------------------------------------------
def s3_average(p1, p2, w: float = W_S1):
    assert p1.shape == p2.shape and p1.shape[1] == len(MODEL_ORDER)
    return w * p1 + (1 - w) * p2


def timer():
    t0 = time.time()
    return lambda: round(time.time() - t0, 1)
