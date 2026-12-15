"""
audit_cp2_leakage.py — Checkpoint 2 程式的 Data Leakage 稽核（唯讀；不修改 CP2 任何檔案，不重跑已完成的實驗）

執行方式（用 CP2 的環境，確保與正式實驗相同的套件版本）：
    cd part_c/01_stylometry_and_fusion/CP2/C_integration_kit
    PYTHONDONTWRITEBYTECODE=1 ../../CP1/C_stylometric_analysis/.venv/bin/python audit/audit_cp2_leakage.py

檢查項目
--------
A1 外層 fold：重新產生的 fold 與 CP2 `results/folds.csv` 完全相同；prompt 不跨折。
A2 內層切分：每個外層 fold 的 3 個內層切分都只用外層訓練集，且內層 prompt 也不重疊。
A3 fit 索引紀錄：攔截 `build_matrices`，確認 E4／E5a／E5b 在巢狀 CV 中每一次 fit 只用到外層訓練集。
A4 驗證集擾動不變性：把驗證集的文字、文體特徵、標籤、prompt_id 全部破壞，訓練矩陣與學到的詞彙表必須完全不變。
A5 標籤置換健全性檢查：把標籤隨機打亂後跑完整巢狀 CV（E3、E4），BA 應接近隨機 1/18。
A6 文體特徵無狀態：單篇計算與批次計算結果相同；`stylo_features.py` 原始碼不讀 model／prompt_id／id。
A7 資料層級：不同 prompt 之間是否有完全相同或高度相似的文章（會讓 prompt 分組失效）。
A8 靜態掃描：列出 CP2 程式中所有 fit／fit_transform 呼叫位置。

輸出：audit/audit_results/*.json、*.csv；結論寫在 ../LEAKAGE_AUDIT.md。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # 不在 CP2 資料夾產生 __pycache__

KIT = Path(__file__).resolve().parents[1]
FP = KIT.parent
CP2 = FP / "C_checkpoint2_feature_engineering"
OUT = KIT / "audit" / "audit_results"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CP2))

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import scipy.sparse as sp                            # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer   # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity          # noqa: E402

import cp2_experiments as XP                         # noqa: E402
import stylo_features as SF                          # noqa: E402

RESULTS: dict = {}


def record(key, ok, **detail):
    RESULTS[key] = {"pass": bool(ok), **detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {key}: " + "; ".join(f"{k}={v}" for k, v in detail.items() if not isinstance(v, (list, dict))))


df = pd.read_csv(FP.parent.parent / "name-that-llm" / "train.csv", dtype=str, keep_default_na=False)
texts, y, groups = df.text.to_numpy(), df.model.to_numpy(), df.prompt_id.to_numpy()
F = SF.extract_dataframe(texts)[SF.ALL_FEATURES]

# ---------------------------------------------------------------- A1
fold = XP.make_outer_folds(groups)
saved = pd.read_csv(CP2 / "results" / "folds.csv")
same = (saved.id.to_numpy() == df.id.to_numpy()).all() and (saved.fold.to_numpy() == fold).all()
per_prompt = pd.Series(fold).groupby(groups).nunique()
overlaps = [len(set(groups[fold != k]) & set(groups[fold == k])) for k in range(XP.N_OUTER)]
record("A1_outer_folds", same and (per_prompt == 1).all() and sum(overlaps) == 0,
       identical_to_cp2_folds_csv=bool(same), prompts_in_multiple_folds=int((per_prompt > 1).sum()),
       train_val_prompt_overlap_per_fold=overlaps)

# ---------------------------------------------------------------- A2
a2 = []
for k in range(XP.N_OUTER):
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    for j, (itr, iva) in enumerate(XP.inner_splits(groups[tr])):
        a, b = tr[itr], tr[iva]
        a2.append({"outer": k, "inner": j, "fit_rows_in_outer_val": int(np.isin(a, va).sum()),
                   "eval_rows_in_outer_val": int(np.isin(b, va).sum()),
                   "inner_prompt_overlap": len(set(groups[a]) & set(groups[b])),
                   "inner_train_prompts": len(set(groups[a])), "inner_val_prompts": len(set(groups[b]))})
a2 = pd.DataFrame(a2)
a2.to_csv(OUT / "A2_inner_splits.csv", index=False)
record("A2_inner_splits", (a2[["fit_rows_in_outer_val", "eval_rows_in_outer_val", "inner_prompt_overlap"]] == 0).all().all(),
       n_inner_splits=len(a2), max_outer_val_rows_used=int(a2[["fit_rows_in_outer_val", "eval_rows_in_outer_val"]].max().max()))

# ---------------------------------------------------------------- A3
calls = []
_orig_build = XP.build_matrices


def _recording_build(spec, texts_, F_, y_, groups_, tr_, va_):
    calls.append((spec.key, np.asarray(tr_).copy(), np.asarray(va_).copy()))
    return _orig_build(spec, texts_, F_, y_, groups_, tr_, va_)


XP.build_matrices = _recording_build
a3 = []
t0 = time.time()
for spec in [XP.ExpSpec("E4", "", word=True, char=True, stylo="all"),
             XP.ExpSpec("E5a", "", word=True, char=True, stylo="mi"),
             XP.ExpSpec("E5b", "", word=True, char=True, stylo="eta")]:
    k = 0
    calls.clear()
    XP.run_outer_fold(spec, k, texts, F, y, groups, fold, c_grid=[1.0])   # 只為了攔截索引，C 網格縮成 1 個值
    tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
    for n, (_, fit_idx, ev_idx) in enumerate(calls):
        final = n == len(calls) - 1
        a3.append({"spec": spec.key, "call": n, "role": "outer_final" if final else "inner",
                   "n_fit_rows": len(fit_idx), "fit_rows_in_outer_val": int(np.isin(fit_idx, va).sum()),
                   "eval_rows_in_outer_val": int(np.isin(ev_idx, va).sum()),
                   "final_fit_equals_outer_train": bool(final and np.array_equal(np.sort(fit_idx), tr))})
XP.build_matrices = _orig_build
a3 = pd.DataFrame(a3)
a3.to_csv(OUT / "A3_fit_index_trace.csv", index=False)
ok3 = (a3.fit_rows_in_outer_val == 0).all() and (a3[a3.role == "inner"].eval_rows_in_outer_val == 0).all() \
    and a3[a3.role == "outer_final"].final_fit_equals_outer_train.all()
record("A3_fit_index_trace", ok3, n_build_calls=len(a3), seconds=round(time.time() - t0, 1))

# ---------------------------------------------------------------- A4
k = 0
tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
rng = np.random.default_rng(0)
texts_bad = texts.copy()
texts_bad[va] = np.array([t[::-1] + " ’—“ LEAK zzqx" for t in texts[va]])
F_bad = F.astype(float)                      # 允許寫入浮點雜訊（訓練列數值不變）
F_bad.iloc[va] = F.iloc[va].to_numpy() * rng.uniform(0.1, 10.0, size=F.iloc[va].shape) + 3.0
F_bad.loc[F_bad.index[va], SF.NOMINAL_FEATURES] = 3
y_bad = y.copy(); y_bad[va] = rng.permutation(y[va])
groups_bad = groups.copy(); groups_bad[va] = groups[tr][:len(va)]     # 甚至讓驗證列冒用訓練 prompt
a4 = []
for spec in [XP.ExpSpec("word", "", word=True), XP.ExpSpec("char", "", char=True),
             XP.ExpSpec("char_norm", "", char=True, char_normalized=True),
             XP.ExpSpec("stylo_all", "", stylo="all"), XP.ExpSpec("fused_all", "", word=True, char=True, stylo="all"),
             XP.ExpSpec("fused_mi", "", word=True, char=True, stylo="mi"),
             XP.ExpSpec("fused_eta", "", word=True, char=True, stylo="eta")]:
    X1, _, i1 = XP.build_matrices(spec, texts, F, y, groups, tr, va)
    X2, _, i2 = XP.build_matrices(spec, texts_bad, F_bad, y_bad, groups_bad, tr, va)
    diff = abs(X1 - X2).max() if X1.shape == X2.shape else np.inf
    kept_same = True
    if "stylo_block" in i1:
        kept_same = i1["stylo_block"].keep_cols == i2["stylo_block"].keep_cols
    a4.append({"spec": spec.key, "train_shape": X1.shape, "max_abs_diff_train_matrix": float(diff),
               "stylo_selected_cols_identical": kept_same})
a4 = pd.DataFrame(a4)
a4.to_csv(OUT / "A4_validation_perturbation.csv", index=False)
record("A4_validation_perturbation", (a4.max_abs_diff_train_matrix == 0).all() and a4.stylo_selected_cols_identical.all(),
       n_specs=len(a4), worst_diff=float(a4.max_abs_diff_train_matrix.max()))

# ---------------------------------------------------------------- A5
a5_rows = []
y_perm = np.random.default_rng(2026).permutation(y)
for spec in [XP.ExpSpec("E3_permuted_labels", "", stylo="all"),
             XP.ExpSpec("E4_permuted_labels", "", word=True, char=True, stylo="all")]:
    t0 = time.time()
    r, _, _ = XP.run_experiment(spec, texts, F, y_perm, groups, fold)
    for _, row in r.iterrows():
        a5_rows.append({"experiment": spec.key, "fold": int(row.fold), "C": row.C,
                        "balanced_accuracy": row.balanced_accuracy, "macro_f1": row.macro_f1})
    print(f"   {spec.key}: BA = {r.balanced_accuracy.mean():.4f} ± {r.balanced_accuracy.std(ddof=1):.4f}（{time.time() - t0:.0f} 秒）")
a5 = pd.DataFrame(a5_rows)
a5.to_csv(OUT / "A5_label_permutation.csv", index=False)
# 隨機猜測下單折 BA 的抽樣標準差約 sqrt(p(1-p)/30)/sqrt(18) ≈ 0.010；5 折平均約 0.0045
summ = a5.groupby("experiment").balanced_accuracy.agg(["mean", "std"])
record("A5_label_permutation", (summ["mean"] < 1 / 18 + 0.03).all(),
       chance=round(1 / 18, 4), **{f"{e}_mean_BA": round(m, 4) for e, m in summ["mean"].items()})

# ---------------------------------------------------------------- A6
idx = np.random.default_rng(1).choice(len(texts), 200, replace=False)
single = pd.DataFrame([SF.extract_features(texts[i]) for i in idx])[SF.ALL_FEATURES]
batch = F.iloc[idx].reset_index(drop=True)
import ast                                                # noqa: E402
tree = ast.parse((CP2 / "stylo_features.py").read_text())
docstrings = {id(n.body[0].value) for n in ast.walk(tree)
              if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
              and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
BANNED = {"model", "prompt_id", "id", "provider", "fold"}
forbidden = sorted({getattr(n, "attr", None) or getattr(n, "id", None) or n.value
                    for n in ast.walk(tree)
                    if (isinstance(n, ast.Attribute) and n.attr in BANNED)
                    or (isinstance(n, ast.Name) and n.id in BANNED)
                    or (isinstance(n, ast.Constant) and id(n) not in docstrings and n.value in BANNED)})
# 只檢查程式碼本身（AST，排除 docstring 與註解）：不得存取 model／prompt_id／id／provider／fold
diff6 = float((single - batch).abs().max().max())
record("A6_stateless_features", diff6 == 0 and not forbidden, max_abs_diff_single_vs_batch=diff6,
       forbidden_tokens_in_source=forbidden)

# ---------------------------------------------------------------- A7
exact_dup = int(df.duplicated("text").sum())
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(5, 5), min_df=1, sublinear_tf=True)
Xc = vec.fit_transform(texts)
S = cosine_similarity(Xc, dense_output=False).tocoo()
mask = (S.row < S.col) & (S.data >= 0.8)
pairs = pd.DataFrame({"i": S.row[mask], "j": S.col[mask], "cos": S.data[mask]})
pairs["same_prompt"] = groups[pairs.i] == groups[pairs.j]
pairs["cross_fold"] = fold[pairs.i] != fold[pairs.j]
cross_prompt = pairs[~pairs.same_prompt]
top_cross = cross_prompt.sort_values("cos", ascending=False).head(20)
top_cross.assign(prompt_i=groups[top_cross.i], prompt_j=groups[top_cross.j], id_i=df.id.to_numpy()[top_cross.i],
                 id_j=df.id.to_numpy()[top_cross.j]).drop(columns=["i", "j"]).to_csv(OUT / "A7_near_duplicates_cross_prompt.csv", index=False)
max_cross = float(cross_prompt.cos.max()) if len(cross_prompt) else 0.0
# 不同 prompt 之間的最高相似度（不設門檻）
dense_max = 0.0
for start in range(0, len(texts), 500):
    blk = cosine_similarity(Xc[start:start + 500], Xc).astype(np.float32)
    for r in range(blk.shape[0]):
        blk[r, groups == groups[start + r]] = 0
    dense_max = max(dense_max, float(blk.max()))
record("A7_data_level_duplicates", exact_dup == 0 and len(cross_prompt) == 0, exact_duplicate_texts=exact_dup,
       pairs_cos_ge_0_8_total=len(pairs), pairs_cos_ge_0_8_cross_prompt=len(cross_prompt),
       max_cross_prompt_char5_cosine=round(dense_max, 4))

# ---------------------------------------------------------------- A8
sites = []
for fname in ["cp2_experiments.py", "stylo_features.py"]:
    for n, line in enumerate((CP2 / fname).read_text().splitlines(), 1):
        if re.search(r"\.fit\(|fit_transform\(|mutual_info_classif\(|\.mean\(0\)|\.std\(0\)", line):
            sites.append({"file": fname, "line": n, "code": line.strip()})
pd.DataFrame(sites).to_csv(OUT / "A8_fit_call_sites.csv", index=False)
record("A8_static_fit_sites_listed", True, n_sites=len(sites))

(OUT / "audit_summary.json").write_text(json.dumps(
    {"date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "checks": RESULTS}, ensure_ascii=False, indent=2, default=str))
print("\n全部檢查：", "PASS" if all(v["pass"] for v in RESULTS.values()) else "有項目未通過，請看上方")
