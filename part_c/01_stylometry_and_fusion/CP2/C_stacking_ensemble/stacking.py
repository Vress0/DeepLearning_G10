"""
stacking.py — TF-IDF＋文體（S1）與 RoBERTa＋文體（S2）的 Soft Voting／加權 Soft Voting／Stacking（巢狀、防洩漏）

切分層級（全部依 prompt_id 分組）
--------------------------------
外層：與 CP2 相同的 5-Fold GroupKFold（random_state=42）。外層驗證集只在最後評分一次。
內層：在每個外層訓練集內做 GroupKFold(5, shuffle=True, random_state=42)。兩個基底模型使用**同一組**內層切分，
      產生外層訓練集每一篇文章的 OOF 機率（meta-train）。
S4 的權重、S5 的標準化器與 Logistic Regression（含其 C）只用 meta-train 決定／fit。
S5 的 C 再以 meta-train 上的 GroupKFold(5)（依 prompt）選擇。

基底模型
--------
S1（＝CP2 E4）：Word＋Char TF-IDF＋文體區塊（CP2 `build_matrices`，唯讀匯入）＋LogisticRegression；C 使用 CP2 在該外層 fold
     以內層 CV 選出的值（只來自外層訓練集），內層 OOF 模型沿用同一個 C。
S2（＝Transformer fusion T1）：凍結 RoBERTa embedding＋122 個文體特徵＋FusionHead（3 seed 平均機率）；
     每次訓練都在「該次的訓練集」內依 prompt 切 early-stopping 集。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
FP = Path(__file__).resolve().parents[1]
for p in (FP / "C_checkpoint2_feature_engineering", FP / "C_integration_kit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
from sklearn.metrics import balanced_accuracy_score                 # noqa: E402
from sklearn.model_selection import GroupKFold                      # noqa: E402
from sklearn.preprocessing import StandardScaler                    # noqa: E402

from stylo_kit import MODEL_ORDER, StyloFeaturizer                  # noqa: E402
from stylo_kit.cv import early_stopping_split                       # noqa: E402

SEED = 42
N_INNER = 5
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)                    # S4：S1 的權重 w（S2 為 1−w）
META_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]                  # S5
EPS = 1e-7


def inner_splits(groups_tr):
    """外層訓練集內的內層切分（回傳相對於外層訓練集的位置索引）。兩個基底模型共用。"""
    gkf = GroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
    return list(gkf.split(np.zeros(len(groups_tr)), groups=np.asarray(groups_tr)))


def _reorder(proba, classes):
    """sklearn 的 classes_ 是字母順序；轉成固定的 MODEL_ORDER 欄位順序。"""
    idx = [list(classes).index(m) for m in MODEL_ORDER]
    return proba[:, idx]


# ---------------------------------------------------------------------------
# 基底模型 S1：TF-IDF＋文體（CP2 E4）
# ---------------------------------------------------------------------------
def base_tfidf_fold(k, texts, F, y, groups, fold, C):
    """回傳外層驗證機率、外層訓練集的內層 OOF 機率、每次 fit 使用的列（供洩漏檢查）。"""
    import cp2_experiments as XP
    spec = XP.ExpSpec("E4", "", word=True, char=True, stylo="all")
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    log, t0 = [], time.time()

    def fit_predict(a, b):
        Xa, Xb, _ = XP.build_matrices(spec, texts, F, y, groups, a, b)
        clf = LogisticRegression(C=C, **XP.LR_PARAMS).fit(Xa, y[a])
        log.append({"fold": k, "fit_rows": a.copy(), "pred_rows": b.copy(), "n_iter": int(clf.n_iter_[0])})
        return _reorder(clf.predict_proba(Xb), clf.classes_)

    p_val = fit_predict(tr, va)
    inner = np.full((len(tr), len(MODEL_ORDER)), np.nan)
    for itr, iva in inner_splits(groups[tr]):
        inner[iva] = fit_predict(tr[itr], tr[iva])
    return {"fold": k, "val_idx": va, "train_idx": tr, "p_val": p_val, "p_inner": inner,
            "fit_log": log, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# 基底模型 S2：RoBERTa＋文體（Transformer fusion T1）
# ---------------------------------------------------------------------------
def _train_T1(a, b, emb, raw, y_ids, groups, cfg, log, k):
    from stylo_kit.experiment import predict_proba, train_head
    fz = StyloFeaturizer("all").fit(raw.iloc[a])                       # 只用這次的訓練列
    S = fz.transform(raw)
    fit_pos, es_pos = early_stopping_split(groups[a])                  # early stopping 也在訓練列內
    fit, es = a[fit_pos], a[es_pos]
    probs = []
    for seed in cfg.seeds:
        m, ep, _ = train_head("concat", emb[fit], S[fit], y_ids[fit], emb[es], S[es], y_ids[es], cfg, seed)
        probs.append(predict_proba(m, emb[b], S[b], cfg.device))
    log.append({"fold": k, "fit_rows": a.copy(), "pred_rows": b.copy(), "featurizer_rows": int(fz.n_fit_samples_)})
    return np.mean(probs, 0)


def base_roberta_fold(k, emb, raw, y_ids, groups, fold, cfg):
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    log, t0 = [], time.time()
    p_val = _train_T1(tr, va, emb, raw, y_ids, groups, cfg, log, k)
    inner = np.full((len(tr), len(MODEL_ORDER)), np.nan)
    for itr, iva in inner_splits(groups[tr]):
        inner[iva] = _train_T1(tr[itr], tr[iva], emb, raw, y_ids, groups, cfg, log, k)
    return {"fold": k, "val_idx": va, "train_idx": tr, "p_val": p_val, "p_inner": inner,
            "fit_log": log, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# Meta 層（只用 meta-train＝外層訓練集的內層 OOF 機率）
# ---------------------------------------------------------------------------
def _ba(y_ids, p):
    return balanced_accuracy_score(y_ids, p.argmax(1))


def choose_weight(pA, pB, y_ids):
    """S4：在 meta-train 上選 w（S1 的權重）；同分時取最接近 0.5 的值。"""
    scores = np.array([_ba(y_ids, w * pA + (1 - w) * pB) for w in W_GRID])
    best = scores.max()
    cand = W_GRID[np.isclose(scores, best)]
    w = float(cand[np.argmin(np.abs(cand - 0.5))])
    return w, pd.DataFrame({"w": W_GRID, "meta_train_ba": scores})


def meta_features(pA, pB):
    return np.hstack([np.log(np.clip(pA, EPS, 1)), np.log(np.clip(pB, EPS, 1))])


def fit_meta_lr(pA, pB, y_ids, groups):
    """S5：特徵＝兩個模型的 log 機率（36 維）→ StandardScaler → 多類別 LR；C 以 meta-train 上的 GroupKFold(5) 選擇。"""
    Z = meta_features(pA, pB)
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {}
    for C in META_C_GRID:
        s = []
        for a, b in gkf.split(Z, groups=groups):
            sc = StandardScaler().fit(Z[a])
            m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Z[a]), y_ids[a])
            s.append(balanced_accuracy_score(y_ids[b], m.predict(sc.transform(Z[b]))))
        cv[C] = float(np.mean(s))
    best_C = max(META_C_GRID, key=lambda c: (cv[c], -c))
    sc = StandardScaler().fit(Z)
    m = LogisticRegression(C=best_C, max_iter=5000).fit(sc.transform(Z), y_ids)
    assert list(m.classes_) == list(range(len(MODEL_ORDER)))
    return {"scaler": sc, "model": m, "C": best_C, "cv": cv}


def predict_meta_lr(meta, pA, pB):
    return meta["model"].predict_proba(meta["scaler"].transform(meta_features(pA, pB)))


def run_meta(A: dict, B: dict, y_ids, groups):
    """一個外層 fold 的 S1–S5 外層驗證機率與 meta 決策。A、B 來自同一外層 fold。"""
    assert np.array_equal(A["train_idx"], B["train_idx"]) and np.array_equal(A["val_idx"], B["val_idx"])
    tr = A["train_idx"]
    assert not np.isnan(A["p_inner"]).any() and not np.isnan(B["p_inner"]).any()
    yt, gt = y_ids[tr], groups[tr]
    w, wscan = choose_weight(A["p_inner"], B["p_inner"], yt)
    meta = fit_meta_lr(A["p_inner"], B["p_inner"], yt, gt)
    pv = {"S1_tfidf_stylo": A["p_val"], "S2_roberta_stylo": B["p_val"],
          "S3_soft_vote": 0.5 * A["p_val"] + 0.5 * B["p_val"],
          "S4_weighted_vote": w * A["p_val"] + (1 - w) * B["p_val"],
          "S5_stacking_lr": predict_meta_lr(meta, A["p_val"], B["p_val"])}
    info = {"w_S1": w, "meta_C": meta["C"], "meta_cv": meta["cv"], "w_scan": wscan,
            "meta_train_ba_S1": _ba(yt, A["p_inner"]), "meta_train_ba_S2": _ba(yt, B["p_inner"]),
            "meta_train_ba_S3": _ba(yt, 0.5 * A["p_inner"] + 0.5 * B["p_inner"]),
            "meta_train_rows": tr.copy()}
    return pv, info
