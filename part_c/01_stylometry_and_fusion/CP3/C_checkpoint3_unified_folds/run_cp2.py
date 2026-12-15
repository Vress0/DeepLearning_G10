"""
run_cp2.py — CP2 主實驗 E1–E5b，在統一 fold（Part D）上重跑。

直接呼叫 C_checkpoint2_feature_engineering/cp2_experiments.py 的 run_experiment（唯讀 import），
只把外層 fold 換成 cp3_common.load_unified_folds()。內層選 C 仍是 cp2_experiments.inner_splits
（外層訓練集內 GroupKFold(3)，依 prompt_id），所有 fit 都只在訓練折。

執行（C_stylometric_analysis 的 .venv；從 repo 根目錄）：
    part_c/01_stylometry_and_fusion/CP1/C_stylometric_analysis/.venv/bin/python part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_cp2.py
"""
from __future__ import annotations

import time

import cp3_common as C

C.add_paths(C.CP2_DIR, C.KIT_DIR)

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

import cp2_experiments as XP                                          # noqa: E402
import stylo_features as SF                                           # noqa: E402
from stylo_kit.metrics import compare_conditions                      # noqa: E402

OUT = C.RESULTS / "cp2"
S = XP.ExpSpec
MAIN = {
    "E1": S("E1", "Word TF-IDF", word=True),
    "E2": S("E2", "Word + Char TF-IDF", word=True, char=True),
    "E3": S("E3", "僅文體特徵", stylo="all"),
    "E4": S("E4", "Word + Char + 文體（全部）", word=True, char=True, stylo="all"),
    "E5a": S("E5a", "Word + Char + 文體（MI 篩選）", word=True, char=True, stylo="mi"),
    "E5b": S("E5b", "Word + Char + 文體（η² 篩選）", word=True, char=True, stylo="eta"),
}
# 與 CP2 Notebook 相同的比較（只保留 E1–E5b 之間的 7 組）
COMPARISONS = [
    ("E1", "E2", "E1 → E2：加入 Char TF-IDF"),
    ("E2", "E3", "E2 → E3：TF-IDF 換成僅文體特徵"),
    ("E2", "E4", "E2 → E4：加入全部文體特徵"),
    ("E2", "E5a", "E2 → E5a：加入 MI 篩選文體特徵"),
    ("E2", "E5b", "E2 → E5b：加入 η² 篩選文體特徵"),
    ("E4", "E5a", "E4 → E5a：全部 → MI 篩選"),
    ("E1", "E4", "E1 → E4：Word → 全部融合"),
]


def main():
    rule_sha = C.require_rule()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True); C.CACHE.mkdir(parents=True, exist_ok=True)
    df = C.load_train()
    texts, y, groups = df.text.to_numpy(), df.model.to_numpy(), df.prompt_id.to_numpy()
    assert set(y) == set(XP.MODEL_ORDER)
    fold, fold_info = C.load_unified_folds(df)
    pd.DataFrame(fold_info["per_fold"]).to_csv(OUT / "split_checks.csv", index=False)
    pd.DataFrame({"id": df.id, "prompt_id": groups, "fold": fold}).to_csv(C.CACHE / "fold_rows.csv", index=False)
    print("fold 檢查通過：", {k: v for k, v in fold_info.items() if k != "per_fold"}, flush=True)

    # 文體特徵（無狀態）：重新萃取，並與既有快取逐篇比對
    t0 = time.time()
    F = SF.extract_dataframe(texts)[SF.ALL_FEATURES]
    t_feat = time.time() - t0
    cache_diff = None
    cached = C.CP2_DIR / "results" / "document_features_cp2.csv"
    if cached.exists():
        old = pd.read_csv(cached)
        assert (old.id.astype(str).to_numpy() == df.id.to_numpy()).all()
        cache_diff = float((F.astype(float) - old[SF.ALL_FEATURES].astype(float)).abs().to_numpy().max())
        assert cache_diff < 1e-9, cache_diff
    assert np.isfinite(F.to_numpy(dtype=float)).all()
    print(f"文體特徵 {F.shape}，{t_feat:.1f} 秒；與 CP2 快取最大差異 {cache_diff}", flush=True)

    fold_tables, OOF, RUNTIME = [], {}, {}
    for key, spec in MAIN.items():
        t0 = time.time()
        r, oof, _ = XP.run_experiment(spec, texts, F, y, groups, fold)
        RUNTIME[key] = time.time() - t0
        r.insert(1, "name_zh", spec.name_zh)
        fold_tables.append(r); OOF[key] = oof
        print(f"{key:4s} {spec.name_zh:30s} BA = {r.balanced_accuracy.mean():.4f} ± {r.balanced_accuracy.std(ddof=1):.4f}"
              f"｜C = {r.C.tolist()}｜收斂 {r.converged.all()}｜{RUNTIME[key]:.0f} 秒", flush=True)
    folds_df = pd.concat(fold_tables, ignore_index=True)
    assert folds_df.converged.all(), "有模型未收斂"
    folds_df.to_csv(OUT / "fold_metrics.csv", index=False, encoding="utf-8-sig")

    rows = []
    for key, spec in MAIN.items():
        r = folds_df[folds_df.experiment == key]; p = OOF[key]
        lo, hi = XP.prompt_bootstrap_ci(y, p, groups, n_boot=C.N_BOOT)
        out = {"experiment": key, "name_zh": spec.name_zh}
        for m in ["balanced_accuracy", "macro_f1", "accuracy", "provider_balanced_accuracy"]:
            out[f"{m}_mean"] = r[m].mean(); out[f"{m}_std"] = r[m].std(ddof=1)
        out.update({"oof_balanced_accuracy": balanced_accuracy_score(y, p), "oof_ba_ci95_low": lo, "oof_ba_ci95_high": hi,
                    "oof_macro_f1": f1_score(y, p, average="macro"),
                    **{f"ba_fold{k}": r.set_index("fold").balanced_accuracy[k] for k in range(5)},
                    "C_per_fold": ";".join(f"{c:g}" for c in r.sort_values("fold").C), "runtime_sec": RUNTIME[key]})
        rows.append(out)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "experiment_summary.csv", index=False, encoding="utf-8-sig")

    ft = folds_df.rename(columns={"experiment": "condition"})
    cmp = []
    for a, b, label in COMPARISONS:
        res = compare_conditions(ft, {a: OOF[a], b: OOF[b]}, y, groups, a, b, n_boot=C.N_BOOT)
        res.update({"comparison": label, "verdict": C.verdict(res["ci95_low_pp"], res["ci95_high_pp"], res["folds_improved"])})
        cmp.append(res)
    pd.DataFrame(cmp).to_csv(OUT / "improvement_comparisons.csv", index=False, encoding="utf-8-sig")

    for key in MAIN:
        pd.DataFrame(confusion_matrix(y, OOF[key], labels=XP.MODEL_ORDER), index=XP.MODEL_ORDER,
                     columns=XP.MODEL_ORDER).to_csv(OUT / f"confusion_matrix_{key}.csv", encoding="utf-8-sig")
    pd.DataFrame({k: recall_score(y, OOF[k], labels=XP.MODEL_ORDER, average=None) for k in MAIN},
                 index=XP.MODEL_ORDER).to_csv(OUT / "per_class_recall.csv", encoding="utf-8-sig")

    # 逐篇 OOF（含 id 與標籤）→ cache/（gitignore）
    pd.DataFrame({"id": df.id, "prompt_id": groups, "fold": fold, "true_model": y,
                  **{f"pred_{k}": OOF[k] for k in MAIN}}).to_csv(C.CACHE / "oof_cp2.csv", index=False)

    assert C.md5_file(C.DATA) == C.TRAIN_MD5
    C.write_json(OUT / "run_config.json", {
        "date_run": C.now(), "environment": C.environment(), "submission_rule_sha256": rule_sha,
        "folds": {k: v for k, v in fold_info.items() if k != "per_fold"},
        "outer_cv": "unified folds (Part D StratifiedGroupKFold) loaded from fold_source/shared_prompt_folds.csv",
        "inner_cv": f"cp2_experiments.inner_splits: GroupKFold(n_splits={XP.N_INNER}, shuffle=True, random_state={XP.SEED}) on outer-train groups",
        "C_grid": XP.C_GRID, "word_tfidf": {k: str(v) for k, v in XP.WORD_TFIDF.items()},
        "char_tfidf": {k: str(v) for k, v in XP.CHAR_TFIDF.items()}, "logistic_regression": XP.LR_PARAMS,
        "mi_permutations": XP.MI_PERMUTATIONS, "n_boot": C.N_BOOT, "stylo_features_version": SF.__version__,
        "stylo_cache_max_abs_diff": cache_diff, "runtime_sec": {**RUNTIME, "total": time.time() - t_start},
        "E4_C_per_fold": folds_df[folds_df.experiment == "E4"].set_index("fold").C.to_dict(),
        "smoke": XP.C_GRID == [1.0], "train_csv_md5": C.TRAIN_MD5,
    })
    print(f"完成，總時間 {time.time() - t_start:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
