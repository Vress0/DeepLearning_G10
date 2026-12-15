"""
run_stacking.py — Stacking／Soft Voting S1–S5，在統一 fold（Part D）上重跑。

- 直接呼叫 C_stacking_ensemble/stacking.py（唯讀 import）：base_tfidf_fold、base_roberta_fold、run_meta。
- 外層：統一 fold。內層：stacking.inner_splits（外層訓練集內 GroupKFold(5, shuffle=True, random_state=42)），兩個基底模型共用。
- S1 的 C：run_cp2.py 中 E4 在統一 fold 各外層 fold 以內層 CV 選出的 C（results/cp2/fold_metrics.csv）。
- 再現性檢查：S1 外層預測必須與統一 fold 的 CP2 E4 OOF 逐篇相同；S2 外層機率必須與 run_fusion.py 的 T1 機率相同。

執行（C_transformer_fusion 的 .venv；需先跑完 run_cp2.py、run_fusion.py）：
    part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_stacking.py
"""
from __future__ import annotations

import os
import time

import cp3_common as C

C.add_paths(C.ST_DIR, C.CP2_DIR, C.KIT_DIR)

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from joblib import Parallel, delayed                                  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

import stacking as ST                                                 # noqa: E402
import stylo_features as SF                                           # noqa: E402
from stylo_kit import MODEL_ORDER, PROVIDER, decode_labels, encode_labels, extract_raw  # noqa: E402
from stylo_kit.experiment import HeadTrainConfig                      # noqa: E402
from stylo_kit.metrics import ResultCollector                         # noqa: E402

OUT = C.RESULTS / "stacking"
SMOKE = os.environ.get("CP3_SMOKE_DIR") is not None
CFG = HeadTrainConfig(seeds=(0,), max_epochs=3, patience=2, device="cpu") if SMOKE else HeadTrainConfig(seeds=(0, 1, 2), device="cpu")
N_BOOT = 50 if SMOKE else C.N_BOOT
METHODS = ["S1_tfidf_stylo", "S2_roberta_stylo", "S3_soft_vote", "S4_weighted_vote", "S5_stacking_lr"]
LABEL = {"S1_tfidf_stylo": "S1 TF-IDF＋文體", "S2_roberta_stylo": "S2 RoBERTa＋文體", "S3_soft_vote": "S3 等權重平均",
         "S4_weighted_vote": "S4 加權平均", "S5_stacking_lr": "S5 Stacking（LR）"}
COMP = [("S1_tfidf_stylo", "S5_stacking_lr", "S1 → S5 Stacking（主要）", "主要"),
        ("S1_tfidf_stylo", "S3_soft_vote", "S1 → S3 等權重平均", "次要"),
        ("S1_tfidf_stylo", "S4_weighted_vote", "S1 → S4 加權平均", "次要"),
        ("S2_roberta_stylo", "S3_soft_vote", "S2 → S3 等權重平均", "次要"),
        ("S2_roberta_stylo", "S4_weighted_vote", "S2 → S4 加權平均", "次要"),
        ("S2_roberta_stylo", "S5_stacking_lr", "S2 → S5 Stacking", "次要"),
        ("S3_soft_vote", "S4_weighted_vote", "S3 → S4（學權重的效果）", "次要"),
        ("S3_soft_vote", "S5_stacking_lr", "S3 → S5（meta-classifier 的效果）", "次要"),
        ("S1_tfidf_stylo", "S2_roberta_stylo", "S1 → S2（兩個基底模型）", "參考")]


def main():
    rule_sha = C.require_rule()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True); C.TEST.mkdir(parents=True, exist_ok=True)
    df = C.load_train()
    texts, y, groups = df.text.to_numpy(), df.model.to_numpy(), df.prompt_id.to_numpy()
    yi = encode_labels(y)
    fold, fold_info = C.load_unified_folds(df)

    cp2_fm = pd.read_csv(C.RESULTS / "cp2" / "fold_metrics.csv")
    C_S1 = {int(k): float(v) for k, v in cp2_fm[cp2_fm.experiment == "E4"].set_index("fold").C.items()}
    assert sorted(C_S1) == [0, 1, 2, 3, 4]
    print("S1 的 C（取自統一 fold 的 CP2 E4 內層 CV）：", C_S1, flush=True)

    F = SF.extract_dataframe(texts)[SF.ALL_FEATURES]
    RAW = extract_raw(list(texts))
    assert np.abs(F.to_numpy(float) - RAW.to_numpy(float)).max() == 0
    EMB = np.load(C.TF_DIR / "embeddings" / "roberta_base_meanpool.npy")
    assert (pd.read_csv(C.TF_DIR / "embeddings" / "ids.csv", dtype=str).id.to_numpy() == df.id.to_numpy()).all()

    # ---- 基底模型 S1（TF-IDF＋文體）----
    t0 = time.time()
    A = {r["fold"]: r for r in Parallel(n_jobs=5)(
        delayed(ST.base_tfidf_fold)(k, texts, F, y, groups, fold, C_S1[k]) for k in range(5))}
    t_A = time.time() - t0
    cp2_oof = pd.read_csv(C.CACHE / "oof_cp2.csv", dtype=str)
    predA = np.empty(len(df), dtype=object)
    for k, r in A.items():
        assert np.array_equal(np.sort(r["val_idx"]), np.where(fold == k)[0])
        predA[r["val_idx"]] = decode_labels(r["p_val"].argmax(1))
    repro_A = float((predA == cp2_oof.pred_E4.to_numpy()).mean())
    print(f"S1：{t_A:.0f} 秒；外層預測與統一 fold CP2 E4 一致比例 = {repro_A:.4f}", flush=True)
    if not SMOKE:
        assert repro_A == 1.0

    # ---- 基底模型 S2（RoBERTa＋文體）----
    t0 = time.time()
    B = {k: ST.base_roberta_fold(k, EMB, RAW, yi, groups, fold, CFG) for k in range(5)}
    t_B = time.time() - t0
    pB = np.full((len(df), 18), np.nan)
    for k, r in B.items():
        pB[r["val_idx"]] = r["p_val"]
    repro_B = float(np.abs(pB - np.load(C.CACHE / "oof_proba_T1_transformer_stylo122.npy")).max())
    print(f"S2：{t_B:.0f} 秒；與統一 fold T1 機率最大差異 = {repro_B:.2e}", flush=True)
    if not SMOKE:
        assert repro_B < 1e-6

    # ---- meta 層 ----
    RC = ResultCollector(decode_labels(yi), groups)
    P = {m: np.full((len(df), 18), np.nan) for m in METHODS}
    INFOS = []
    for k in range(5):
        pv, info = ST.run_meta(A[k], B[k], yi, groups)
        va = A[k]["val_idx"]
        for m in METHODS:
            P[m][va] = pv[m]; RC.add(m, k, va, decode_labels(pv[m].argmax(1)))
        info["fold"] = k; INFOS.append(info)
    pd.DataFrame([{"fold": i["fold"], "w_S1_S4": i["w_S1"], "meta_C_S5": i["meta_C"], "meta_train_ba_S1": i["meta_train_ba_S1"],
                   "meta_train_ba_S2": i["meta_train_ba_S2"], "meta_train_ba_S3": i["meta_train_ba_S3"],
                   "meta_train_rows": len(i["meta_train_rows"])} for i in INFOS]).to_csv(C.TEST / "stacking_meta_decisions_per_fold.csv", index=False)
    pd.concat([i["w_scan"].assign(fold=i["fold"]) for i in INFOS]).to_csv(C.TEST / "stacking_S4_weight_scan_meta_train.csv", index=False)
    pd.DataFrame([{"fold": i["fold"], **{f"C={c}": v for c, v in i["meta_cv"].items()}} for i in INFOS]).to_csv(
        C.TEST / "stacking_S5_meta_C_cv.csv", index=False)

    # ---- 分數 ----
    ft = RC.fold_table(); ft.to_csv(OUT / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(42)
    ug = np.unique(groups); idx_g = {g: np.where(groups == g)[0] for g in ug}
    boots = [np.concatenate([idx_g[g] for g in rng.choice(ug, len(ug), replace=True)]) for _ in range(N_BOOT)]
    rows = []
    for m in METHODS:
        s = ft[ft.condition == m].set_index("fold").sort_index(); oof = RC.oof(m)
        bb = np.array([balanced_accuracy_score(y[ix], oof[ix]) for ix in boots])
        rows.append({"key": m, "label": LABEL[m], **{f"ba_fold{k}": s.balanced_accuracy[k] for k in range(5)},
                     **{f"f1_fold{k}": s.macro_f1[k] for k in range(5)}, "pba_mean": s.provider_balanced_accuracy.mean(),
                     "oof_ba": balanced_accuracy_score(y, oof), "oof_ba_ci95_low": np.quantile(bb, 0.025),
                     "oof_ba_ci95_high": np.quantile(bb, 0.975), "oof_macro_f1": f1_score(y, oof, average="macro")})
    perf = pd.DataFrame(rows).set_index("key")
    for mm in ["ba", "f1"]:
        cols = [f"{mm}_fold{k}" for k in range(5)]
        perf[f"{mm}_mean"], perf[f"{mm}_std"] = perf[cols].mean(axis=1), perf[cols].std(axis=1, ddof=1)
    perf["dBA_vs_S1_pp"] = (perf.ba_mean - perf.loc["S1_tfidf_stylo", "ba_mean"]) * 100
    perf.to_csv(OUT / "performance_summary.csv", encoding="utf-8-sig")

    cmp = []
    for a, b, lab, kind in COMP:
        r = RC.compare(a, b, n_boot=N_BOOT)
        r.update({"comparison": lab, "type": kind, "verdict": C.verdict(r["ci95_low_pp"], r["ci95_high_pp"], r["folds_improved"])})
        cmp.append(r)
    pd.DataFrame(cmp).to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")

    for m in METHODS:
        pd.DataFrame(confusion_matrix(y, RC.oof(m), labels=MODEL_ORDER), index=MODEL_ORDER, columns=MODEL_ORDER).to_csv(
            OUT / f"confusion_matrix_{m}.csv", encoding="utf-8-sig")
    pd.DataFrame({m.split("_")[0]: recall_score(y, RC.oof(m), labels=MODEL_ORDER, average=None) for m in METHODS},
                 index=MODEL_ORDER).to_csv(OUT / "per_class_recall.csv", encoding="utf-8-sig")
    pd.DataFrame([{"method": m, "agree_with_S1": float((RC.oof(m) == RC.oof("S1_tfidf_stylo")).mean()),
                   "agree_with_S2": float((RC.oof(m) == RC.oof("S2_roberta_stylo")).mean()),
                   "within_provider_error_share": np.mean([PROVIDER[a] == PROVIDER[b] for a, b in zip(y, RC.oof(m)) if a != b])}
                  for m in METHODS]).to_csv(C.TEST / "stacking_error_structure.csv", index=False)

    # ---- 洩漏檢查 K2（每次 fit 的列）、K3（meta-train 不含外層驗證）----
    k2 = []
    for name, R in [("S1", A), ("S2", B)]:
        for k, r in R.items():
            va = r["val_idx"]
            for i, lg in enumerate(r["fit_log"]):
                k2.append({"base": name, "fold": k, "fit": i, "role": "outer" if i == 0 else "inner",
                           "fit_rows_in_outer_val": int(np.isin(lg["fit_rows"], va).sum()),
                           "pred_prompts_seen_in_fit": len(set(groups[lg["pred_rows"]]) & set(groups[lg["fit_rows"]])),
                           "inner_pred_rows_outside_outer_train": int((~np.isin(lg["pred_rows"], r["train_idx"])).sum()) if i > 0 else 0})
    k2 = pd.DataFrame(k2); k2.to_csv(OUT / "leakage_K2_fit_trace.csv", index=False)
    ok_k2 = bool((k2[["fit_rows_in_outer_val", "pred_prompts_seen_in_fit", "inner_pred_rows_outside_outer_train"]] == 0).all().all())
    ok_k3 = all(not np.isin(i["meta_train_rows"], A[i["fold"]]["val_idx"]).any() for i in INFOS)
    assert ok_k2 and ok_k3

    C.CACHE.mkdir(parents=True, exist_ok=True)
    for m in METHODS:
        np.save(C.CACHE / f"oof_proba_{m}.npy", P[m])
    pd.DataFrame({"id": df.id, "prompt_id": groups, "fold": fold, "true_model": y,
                  **{f"pred_{m}": RC.oof(m) for m in METHODS}}).to_csv(C.CACHE / "oof_stacking.csv", index=False)

    assert C.md5_file(C.DATA) == C.TRAIN_MD5
    C.write_json(OUT / "run_config.json", {
        "date_run": C.now(), "environment": C.environment(), "submission_rule_sha256": rule_sha,
        "folds": {k: v for k, v in fold_info.items() if k != "per_fold"},
        "inner_cv": f"stacking.inner_splits: GroupKFold({ST.N_INNER}, shuffle=True, random_state={ST.SEED}) inside each outer train; shared by both bases",
        "S1": {"C_per_outer_fold": C_S1, "C_source": "unified-fold CP2 E4 inner-CV selection (results/cp2/fold_metrics.csv); reused for inner OOF models",
               "reproduces_cp2_E4_oof": repro_A},
        "S2": {"head_training": {k: v for k, v in CFG.__dict__.items() if k != "conditions"}, "max_abs_diff_vs_fusion_T1": repro_B},
        "S4_w_grid": ST.W_GRID.tolist(), "S5_meta_C_grid": ST.META_C_GRID,
        "leakage": {"K2_fit_trace_clean": ok_k2, "K3_meta_train_excludes_outer_val": ok_k3},
        "n_boot": N_BOOT, "runtime_sec": {"S1": t_A, "S2": t_B, "total": time.time() - t_start}, "smoke": SMOKE,
    })
    print(perf[["ba_mean", "ba_std", "oof_ba", "oof_ba_ci95_low", "oof_ba_ci95_high", "dBA_vs_S1_pp"]].round(4).to_string(), flush=True)
    print(f"完成，總時間 {time.time() - t_start:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
