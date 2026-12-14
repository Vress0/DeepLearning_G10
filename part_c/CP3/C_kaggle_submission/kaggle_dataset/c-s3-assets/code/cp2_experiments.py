"""
cp2_experiments.py — Checkpoint 2 特徵融合與消融實驗的共用程式

防洩漏設計（每一項都只在「該 fold 的訓練集」fit）
------------------------------------------------
- TF-IDF 詞彙表與 IDF、VarianceThreshold、文體特徵篩選（MI／η²）、StandardScaler、Logistic Regression。
- 超參數 C 以 **巢狀（nested）內層 GroupKFold**（同樣依 prompt_id 分組）在外層訓練集內選擇，
  外層驗證集只用來評分，不參與任何選擇。
- 文體特徵是逐篇、無狀態的計算（stylo_features.py），不學習任何資料統計量，因此可以事先算好。
- `model`、`prompt_id`、`id` 從不進入特徵矩陣；prompt_id 只用於切分（以及 Exp 5b 在訓練折內計算 η²）。
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from stylo_features import ALL_FEATURES, FEATURE_TO_GROUP, NOMINAL_FEATURES

# ---------------------------------------------------------------------------
# 全域設定（實驗開始前固定，不依驗證結果調整）
# ---------------------------------------------------------------------------
SEED = 42
N_OUTER, N_INNER = 5, 3
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]   # 先試 0.01–100 時 E1/E3 落在邊界，故擴大
CLIP = 5.0                       # 標準化後截斷於 ±5，避免極端值（如單句長文）主導線性模型

WORD_TFIDF = dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                  token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
CHAR_TFIDF = dict(analyzer="char", ngram_range=(1, 5), min_df=2, sublinear_tf=True, lowercase=False,
                  dtype=np.float32)
LR_PARAMS = dict(solver="lbfgs", max_iter=5000, tol=1e-4)          # sklearn 1.9：多類別預設 multinomial
SVM_PARAMS = dict(max_iter=20000, dual="auto", random_state=SEED)

MI_PERMUTATIONS = 20             # Exp 5a：打亂標籤次數，取 95 百分位作為隨機基準（與 CP1 方法相同）

# 開發用快速檢查（只在設定環境變數 CP2_SMOKE=1 時生效；正式結果不使用）。
# 放在模組層級，joblib 子行程重新 import 時才會套用同樣設定。
if os.environ.get("CP2_SMOKE") == "1":
    C_GRID, MI_PERMUTATIONS = [1.0], 2
    CHAR_TFIDF = {**CHAR_TFIDF, "ngram_range": (2, 3)}

PROVIDER = {
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic", "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic", "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google", "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI", "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "glm-5.3": "ZAI", "glm-5.3-flash": "ZAI", "kimi-k3": "Moonshot AI", "qwen3.8-max": "Qwen",
}
MODEL_ORDER = list(PROVIDER)


# ---------------------------------------------------------------------------
# 實驗規格
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpSpec:
    key: str
    name_zh: str
    word: bool = False
    char: bool = False
    char_normalized: bool = False     # True：char TF-IDF 輸入先做標點字形統一（H1 消融）
    stylo: str | None = None          # None | "all" | "cp1" | "mi" | "eta"
    stylo_weight: float = 1.0         # 融合時文體區塊的權重乘數（基準為 1/sqrt(d)，見 StyloBlock）
    classifier: str = "lr"            # "lr" | "svm"
    stylo_cols: tuple = field(default_factory=tuple)

    @property
    def has_text(self) -> bool:
        return self.word or self.char


def normalize_punct(text: str) -> str:
    """H1 消融用：把彎引號、en/em dash 統一成 ASCII（只用於 Exp 2n，主實驗不使用）。"""
    return (text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
                .replace("—", "-").replace("–", "-"))


# ---------------------------------------------------------------------------
# 文體特徵區塊：one-hot → 去常數 → （篩選）→ 標準化 → 截斷 → 權重
# ---------------------------------------------------------------------------
def expand_stylo(feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """名目字形特徵（0–3）展開成固定 4 欄 one-hot（類別固定，不需 fit）。"""
    out = []
    for c in cols:
        if c in NOMINAL_FEATURES:
            for k, lab in enumerate(["none", "a_only", "b_only", "mixed"]):
                out.append(((feats[c] == k).astype(float)).rename(f"{c}={lab}"))
        else:
            out.append(feats[c].astype(float))
    return pd.concat(out, axis=1)


def base_feature(col: str) -> str:
    return col.split("=")[0]


def eta_squared_model_prompt(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """平衡區組設計的 η² 拆解（只用完整 18 模型的 prompt）：回傳 η²_model、η²_prompt（每欄）。"""
    d = pd.DataFrame({"y": y, "g": groups})
    n_models = d["y"].nunique()
    full = d.groupby("g")["y"].transform("nunique").to_numpy() == n_models
    Xf, yf, gf = X[full], y[full], groups[full]
    grand = Xf.mean(0)
    ss_tot = ((Xf - grand) ** 2).sum(0)
    ss_model = sum((yf == m).sum() * (Xf[yf == m].mean(0) - grand) ** 2 for m in np.unique(yf))
    ss_prompt = sum((gf == p).sum() * (Xf[gf == p].mean(0) - grand) ** 2 for p in np.unique(gf))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(ss_model / ss_tot), np.nan_to_num(ss_prompt / ss_tot)


class StyloBlock:
    """文體特徵前處理；所有統計量只在 fit() 收到的訓練資料上學習。"""

    def __init__(self, mode: str, cols: list[str], weight: float, fused: bool):
        self.mode, self.cols, self.weight, self.fused = mode, cols, weight, fused

    def fit_transform(self, F: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
        E = expand_stylo(F, self.cols)
        X = E.to_numpy()
        keep = X.std(0) > 0                                   # VarianceThreshold（訓練折）
        self.selection_scores = None
        if self.mode == "mi":                                 # Exp 5a：折內 MI ＞ 打亂標籤 95 百分位
            discrete = np.array([np.isin(np.unique(X[:, j]), [0, 1]).all() for j in range(X.shape[1])])
            Xk, dk = X[:, keep], discrete[keep]
            mi = mutual_info_classif(Xk, y, discrete_features=dk, n_neighbors=3, random_state=SEED)
            rng = np.random.default_rng(SEED)
            null = np.array([mutual_info_classif(Xk, rng.permutation(y), discrete_features=dk, n_neighbors=3,
                                                 random_state=SEED) for _ in range(MI_PERMUTATIONS)])
            thr = np.quantile(null, 0.95, axis=0)
            sel = np.zeros_like(keep)
            sel[np.where(keep)[0]] = mi > thr
            self.selection_scores = pd.DataFrame({"mi": mi, "mi_null95": thr}, index=E.columns[keep])
            keep = sel
        elif self.mode == "eta":                              # Exp 5b：折內 η²_model > η²_prompt
            em, ep = eta_squared_model_prompt(X, y, groups)
            self.selection_scores = pd.DataFrame({"eta2_model": em, "eta2_prompt": ep}, index=E.columns)
            keep = keep & (em > ep)
        self.keep_cols = E.columns[keep].tolist()
        Xs = X[:, keep]
        self.mean_, self.std_ = Xs.mean(0), Xs.std(0)
        self.scale_ = (self.weight / np.sqrt(len(self.keep_cols))) if self.fused else 1.0
        return self._apply(Xs)

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        X = expand_stylo(F, self.cols)[self.keep_cols].to_numpy()
        return self._apply(X)

    def _apply(self, X):
        Z = np.clip((X - self.mean_) / self.std_, -CLIP, CLIP)
        return Z * self.scale_


# ---------------------------------------------------------------------------
# 建立某一切分的特徵矩陣（只在 tr 上 fit）
# ---------------------------------------------------------------------------
def build_matrices(spec: ExpSpec, texts: np.ndarray, F: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                   tr: np.ndarray, va: np.ndarray):
    blocks_tr, blocks_va, info = [], [], {}
    if spec.word:
        vec = TfidfVectorizer(**WORD_TFIDF)
        blocks_tr.append(vec.fit_transform(texts[tr])); blocks_va.append(vec.transform(texts[va]))
        info["n_word"] = len(vec.vocabulary_)
    if spec.char:
        src = np.array([normalize_punct(t) for t in texts]) if spec.char_normalized else texts
        vec = TfidfVectorizer(**CHAR_TFIDF)
        blocks_tr.append(vec.fit_transform(src[tr])); blocks_va.append(vec.transform(src[va]))
        info["n_char"] = len(vec.vocabulary_)
    if spec.stylo:
        cols = list(spec.stylo_cols) if spec.stylo_cols else ALL_FEATURES
        blk = StyloBlock(spec.stylo, cols, spec.stylo_weight, fused=spec.has_text)
        blocks_tr.append(sp.csr_matrix(blk.fit_transform(F.iloc[tr], y[tr], groups[tr])))
        blocks_va.append(sp.csr_matrix(blk.transform(F.iloc[va])))
        info["n_stylo"] = len(blk.keep_cols)
        info["stylo_block"] = blk
    Xtr = sp.hstack(blocks_tr).tocsr() if len(blocks_tr) > 1 else sp.csr_matrix(blocks_tr[0])
    Xva = sp.hstack(blocks_va).tocsr() if len(blocks_va) > 1 else sp.csr_matrix(blocks_va[0])
    return Xtr, Xva, info


def make_clf(spec: ExpSpec, C: float):
    if spec.classifier == "svm":
        return LinearSVC(C=C, **SVM_PARAMS)
    return LogisticRegression(C=C, **LR_PARAMS)


def _fit_predict(spec, C, Xtr, ytr, Xva):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = make_clf(spec, C).fit(Xtr, ytr)
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return clf, clf.predict(Xva), conv


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------
def make_outer_folds(groups: np.ndarray) -> np.ndarray:
    """回傳每篇文章的外層 fold 編號（0–4）。所有實驗共用。"""
    fold = np.full(len(groups), -1)
    gkf = GroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(gkf.split(np.zeros(len(groups)), groups=groups)):
        fold[va] = k
    assert (fold >= 0).all()
    return fold


def inner_splits(groups_tr: np.ndarray):
    gkf = GroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
    return list(gkf.split(np.zeros(len(groups_tr)), groups=groups_tr))


# ---------------------------------------------------------------------------
# 單一外層 fold：內層選 C → 外層訓練集重新 fit → 驗證集評分
# ---------------------------------------------------------------------------
def run_outer_fold(spec: ExpSpec, k: int, texts, F, y, groups, fold, c_grid=None, fixed_C=None):
    c_grid = c_grid or C_GRID
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    assert not set(groups[tr]) & set(groups[va]), "prompt 同時出現在訓練與驗證集"
    t0 = time.time()
    inner_scores = {}
    if fixed_C is None:
        scores = {C: [] for C in c_grid}
        for itr, iva in inner_splits(groups[tr]):
            a, b = tr[itr], tr[iva]
            Xa, Xb, _ = build_matrices(spec, texts, F, y, groups, a, b)
            for C in c_grid:
                _, p, _ = _fit_predict(spec, C, Xa, y[a], Xb)
                scores[C].append(balanced_accuracy_score(y[b], p))
        inner_scores = {C: float(np.mean(v)) for C, v in scores.items()}
        best_C = max(c_grid, key=lambda C: (inner_scores[C], -C))       # 同分取較強正則化
    else:                                   # 事後分析用：沿用主實驗在內層 CV 選出的 C（可為 {fold: C}）
        best_C = fixed_C[k] if isinstance(fixed_C, dict) else fixed_C
    Xtr, Xva, info = build_matrices(spec, texts, F, y, groups, tr, va)
    clf, pred, conv = _fit_predict(spec, best_C, Xtr, y[tr], Xva)
    blk = info.pop("stylo_block", None)
    res = dict(
        experiment=spec.key, fold=k, n_train=len(tr), n_val=len(va),
        n_train_prompts=len(set(groups[tr])), n_val_prompts=len(set(groups[va])),
        C=best_C, converged=conv, inner_ba=inner_scores.get(best_C, np.nan),
        balanced_accuracy=balanced_accuracy_score(y[va], pred),
        macro_f1=f1_score(y[va], pred, average="macro"),
        accuracy=accuracy_score(y[va], pred),
        provider_balanced_accuracy=balanced_accuracy_score(
            pd.Series(y[va]).map(PROVIDER), pd.Series(pred).map(PROVIDER)),
        n_features=Xtr.shape[1], seconds=time.time() - t0, **info,
    )
    extras = dict(fold=k, va=va, pred=pred, clf=clf, stylo_block=blk, Xva=Xva, inner_scores=inner_scores)
    return res, extras


def run_experiment(spec: ExpSpec, texts, F, y, groups, fold, n_jobs=N_OUTER, **kw):
    out = Parallel(n_jobs=n_jobs)(delayed(run_outer_fold)(spec, k, texts, F, y, groups, fold, **kw)
                                  for k in range(N_OUTER))
    rows = [r for r, _ in out]
    oof = np.empty(len(y), dtype=object)
    for _, e in out:
        oof[e["va"]] = e["pred"]
    return pd.DataFrame(rows), oof, [e for _, e in out]


# ---------------------------------------------------------------------------
# 評估輔助
# ---------------------------------------------------------------------------
def prompt_bootstrap_diff(y, pred_a, pred_b, groups, n_boot=2000, seed=SEED):
    """以 prompt 為單位的成對 cluster bootstrap：BA(b) − BA(a) 的分布。"""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        gs = rng.choice(ug, size=len(ug), replace=True)
        ix = np.concatenate([idx_by_g[g] for g in gs])
        diffs[i] = balanced_accuracy_score(y[ix], pred_b[ix]) - balanced_accuracy_score(y[ix], pred_a[ix])
    return diffs


def prompt_bootstrap_ci(y, pred, groups, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    vals = np.empty(n_boot)
    for i in range(n_boot):
        ix = np.concatenate([idx_by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        vals[i] = balanced_accuracy_score(y[ix], pred[ix])
    return np.quantile(vals, [0.025, 0.975])


def group_permutation_importance(spec: ExpSpec, extras: list, F: pd.DataFrame, y: np.ndarray,
                                 n_repeats: int = 10, seed: int = SEED) -> pd.DataFrame:
    """在外層驗證集上，依特徵群組同時打亂文體欄（列一起打亂，保留群組內相關），量測 BA 下降。
    模型不重新訓練；TF-IDF 欄位保持不變。"""
    rows = []
    rng = np.random.default_rng(seed)
    for e in extras:
        blk, clf, Xva, va = e["stylo_block"], e["clf"], e["Xva"].tocsc(), e["va"]
        base = balanced_accuracy_score(y[va], clf.predict(Xva))
        n_text = Xva.shape[1] - len(blk.keep_cols)
        Zva = Xva[:, n_text:].toarray()
        col_groups = pd.Series([FEATURE_TO_GROUP[base_feature(c)] for c in blk.keep_cols])
        for g in list(col_groups.unique()) + ["ALL_STYLO"]:
            cols = np.arange(len(blk.keep_cols)) if g == "ALL_STYLO" else np.where(col_groups == g)[0]
            drops = []
            for _ in range(n_repeats):
                Zp = Zva.copy()
                Zp[:, cols] = Zva[rng.permutation(len(va))][:, cols]
                Xp = sp.hstack([Xva[:, :n_text], sp.csr_matrix(Zp)]).tocsr() if n_text else sp.csr_matrix(Zp)
                drops.append(base - balanced_accuracy_score(y[va], clf.predict(Xp)))
            rows.append(dict(experiment=spec.key, fold=e.get("fold", None), group=g, n_cols=len(cols),
                             base_ba=base, ba_drop_mean=float(np.mean(drops)), ba_drop_std=float(np.std(drops))))
    return pd.DataFrame(rows)
