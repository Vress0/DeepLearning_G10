"""
run_fusion.py — Transformer fusion T0／T1／T2，在統一 fold（Part D）上重跑。

- 重用凍結 roberta-base embedding 快取（C_transformer_fusion/embeddings/，SHA-256 固定；編碼器凍結，與 fold 無關）。
- 直接呼叫 C_transformer_fusion/tf_fusion.run_conditions（唯讀 import）；StyloFeaturizer 只在外層訓練集 fit，
  early stopping 集＝外層訓練集內 GroupKFold(5) 的第一折（stylo_kit.cv.iter_fold_splits，與原版相同）。
- E2／E4 參考值讀取 run_cp2.py 在統一 fold 上的新結果。

執行（C_transformer_fusion 的 .venv；需先跑完 run_cp2.py）：
    part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_fusion.py
"""
from __future__ import annotations

import hashlib
import os
import time

import cp3_common as C

C.add_paths(C.TF_DIR, C.KIT_DIR)

import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score  # noqa: E402

import tf_fusion as TF                                                # noqa: E402
import stylo_kit                                                      # noqa: E402
from stylo_kit import MODEL_ORDER, PROVIDER, extract_raw              # noqa: E402
from stylo_kit.experiment import HeadTrainConfig                      # noqa: E402
from stylo_kit.metrics import compare_conditions                      # noqa: E402

OUT = C.RESULTS / "fusion"
EMB_PATH = C.TF_DIR / "embeddings" / "roberta_base_meanpool.npy"
EMB_SHA256 = "29e6180d58ef29d90f9061029dfba6e4f290d0a513d3dda122e2a083fcc5f127"   # C_stacking_ensemble/results/run_config.json
SMOKE = os.environ.get("CP3_SMOKE_DIR") is not None
CFG = HeadTrainConfig(seeds=(0,) if SMOKE else (0, 1, 2), device="cpu", max_epochs=3 if SMOKE else 200)
N_BOOT = 50 if SMOKE else C.N_BOOT
LABEL = {"T0_transformer": "T0 RoBERTa", "T1_transformer_stylo122": "T1 RoBERTa + 文體 122",
         "T2_transformer_stylo94": "T2 RoBERTa + 文體 94"}
COMP = [("T0_transformer", "T1_transformer_stylo122", "T0 → T1：加入 122 個文體特徵（主要）", "主要"),
        ("T0_transformer", "T2_transformer_stylo94", "T0 → T2：加入 94 個文體特徵", "消融"),
        ("T2_transformer_stylo94", "T1_transformer_stylo122", "T2 → T1：再加入 CP2 新增 28 個", "消融"),
        ("E2", "T0_transformer", "E2 → T0：TF-IDF 換成 RoBERTa", "參考"),
        ("E4", "T1_transformer_stylo122", "E4 → T1：TF-IDF+文體 換成 RoBERTa+文體", "參考"),
        ("E4", "T0_transformer", "E4 → T0", "參考")]


def main():
    rule_sha = C.require_rule()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True); C.TEST.mkdir(parents=True, exist_ok=True)
    df = C.load_train()
    texts, y, groups = df.text.tolist(), df.model.to_numpy(), df.prompt_id.to_numpy()
    fold, fold_info = C.load_unified_folds(df)

    EMB = np.load(EMB_PATH)
    ids = pd.read_csv(C.TF_DIR / "embeddings" / "ids.csv", dtype=str).id.to_numpy()
    assert (ids == df.id.to_numpy()).all() and EMB.shape == (len(df), 768) and np.isfinite(EMB).all()
    emb_sha = hashlib.sha256(EMB.tobytes()).hexdigest()
    assert emb_sha == EMB_SHA256, f"embedding 快取與原實驗不同：{emb_sha}"

    RAW = extract_raw(texts)
    cp2_feats = pd.read_csv(C.CP2_DIR / "results" / "document_features_cp2.csv")
    stylo_diff = float((RAW.astype(float) - cp2_feats[RAW.columns].astype(float)).abs().to_numpy().max())
    assert stylo_diff < 1e-9
    print(f"embedding 快取 SHA-256 相符 ✔；文體特徵 {RAW.shape}，與 CP2 最大差異 {stylo_diff:.1e}", flush=True)

    HOOK = []

    def hook(split, fz):
        for f in fz.values():
            assert f.n_fit_samples_ == len(split.train_idx), "featurizer 用到非訓練列"
        for a, b, what in [(split.train_idx, split.val_idx, "train/val"), (split.fit_idx, split.es_idx, "fit/es"),
                           (split.es_idx, split.val_idx, "es/val")]:
            assert not set(groups[a]) & set(groups[b]), what
        assert np.array_equal(np.sort(split.val_idx), np.where(fold == split.fold)[0]), "外層驗證集不是統一 fold"
        HOOK.append({"fold": split.fold, "n_train": len(split.train_idx), "n_fit": len(split.fit_idx), "n_es": len(split.es_idx),
                     "n_val": len(split.val_idx), **{f"stylo_dim_{fs}": f.n_features_out_ for fs, f in fz.items()}})

    t0 = time.time()
    RC = TF.run_conditions(EMB, RAW, y, groups, fold, CFG, TF.CONDITIONS, split_hook=hook)
    t_heads = time.time() - t0
    pd.DataFrame(HOOK).to_csv(OUT / "split_hook_log.csv", index=False)
    assert len(HOOK) == 5

    ens = RC.fold_table("ensemble")
    pd.DataFrame(RC.rows).to_csv(C.TEST / "fusion_fold_metrics_all_seeds.csv", index=False)
    ens.to_csv(OUT / "fold_metrics_ensemble.csv", index=False)

    C.CACHE.mkdir(parents=True, exist_ok=True)
    for c in TF.CONDITIONS:
        P = RC.proba[c]
        assert not np.isnan(P).any()
        np.save(C.CACHE / f"oof_proba_{c}.npy", P)

    # 參考：統一 fold 上的 CP2 E2／E4
    cp2_fm = pd.read_csv(C.RESULTS / "cp2" / "fold_metrics.csv")
    cp2_oof = pd.read_csv(C.CACHE / "oof_cp2.csv", dtype=str)
    assert (cp2_oof.id.to_numpy() == df.id.to_numpy()).all() and (cp2_oof.fold.astype(int).to_numpy() == fold).all()
    OOF = {c: RC.oof(c) for c in TF.CONDITIONS}
    OOF.update({e: cp2_oof[f"pred_{e}"].to_numpy(dtype=object) for e in ["E2", "E4"]})
    fold_tab = pd.concat([ens[["condition", "fold", "balanced_accuracy", "macro_f1", "provider_balanced_accuracy"]],
                          cp2_fm[cp2_fm.experiment.isin(["E2", "E4"])].rename(columns={"experiment": "condition"})[
                              ["condition", "fold", "balanced_accuracy", "macro_f1", "provider_balanced_accuracy"]]])

    rows = []
    for c in list(TF.CONDITIONS) + ["E2", "E4"]:
        s = fold_tab[fold_tab.condition == c].set_index("fold").sort_index()
        rows.append({"key": c, "label": LABEL.get(c, f"CP2 {c}（統一 fold）"),
                     **{f"ba_fold{k}": s.balanced_accuracy[k] for k in range(5)},
                     "ba_mean": s.balanced_accuracy.mean(), "ba_std": s.balanced_accuracy.std(ddof=1),
                     "f1_mean": s.macro_f1.mean(), "f1_std": s.macro_f1.std(ddof=1),
                     "pba_mean": s.provider_balanced_accuracy.mean(), "oof_ba": balanced_accuracy_score(y, OOF[c])})
    perf = pd.DataFrame(rows).set_index("key")
    perf["dBA_vs_T0_pp"] = (perf.ba_mean - perf.loc["T0_transformer", "ba_mean"]) * 100
    perf.to_csv(OUT / "performance_summary.csv", encoding="utf-8-sig")
    seed_tbl = pd.DataFrame(RC.rows)
    seed_tbl = seed_tbl[seed_tbl.seed.astype(str) != "ensemble"].groupby("condition").balanced_accuracy.agg(["mean", "std", "min", "max"])
    seed_tbl.to_csv(C.TEST / "fusion_seed_variation.csv")

    cmp = []
    for a, b, lab, kind in COMP:
        r = compare_conditions(fold_tab, {a: OOF[a], b: OOF[b]}, y, groups, a, b, n_boot=N_BOOT)
        r.update({"comparison": lab, "type": kind, "verdict": C.verdict(r["ci95_low_pp"], r["ci95_high_pp"], r["folds_improved"])})
        cmp.append(r)
    pd.DataFrame(cmp).to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")

    for c in list(TF.CONDITIONS):
        pd.DataFrame(confusion_matrix(y, OOF[c], labels=MODEL_ORDER), index=MODEL_ORDER, columns=MODEL_ORDER).to_csv(
            OUT / f"confusion_matrix_{c}.csv", encoding="utf-8-sig")
    rec = pd.DataFrame({k: recall_score(y, OOF[k], labels=MODEL_ORDER, average=None) for k in ["E2", "E4"] + list(TF.CONDITIONS)},
                       index=MODEL_ORDER)
    rec.to_csv(OUT / "per_class_recall.csv", encoding="utf-8-sig")

    # 洩漏檢查 L5：標籤打亂後重跑 T0／T1，BA 應接近 1/18
    t0 = time.time()
    y_perm = np.random.default_rng(2026).permutation(y)
    RC_perm = TF.run_conditions(EMB, RAW, y_perm, groups, fold, CFG,
                                {k: TF.CONDITIONS[k] for k in ["T0_transformer", "T1_transformer_stylo122"]}, log=lambda *_: None)
    perm = RC_perm.fold_table("ensemble"); perm.to_csv(OUT / "leakage_L5_permuted_labels.csv", index=False)
    perm_mean = perm.groupby("condition").balanced_accuracy.mean().round(4).to_dict()
    if not SMOKE:
        assert all(v < 1 / 18 + 0.03 for v in perm_mean.values()), perm_mean
    print(f"L5 標籤打亂 BA：{perm_mean}（{time.time() - t0:.0f} 秒）", flush=True)

    assert C.md5_file(C.DATA) == C.TRAIN_MD5
    C.write_json(OUT / "run_config.json", {
        "date_run": C.now(), "environment": {**C.environment(), "stylo_kit": stylo_kit.__version__},
        "submission_rule_sha256": rule_sha, "folds": {k: v for k, v in fold_info.items() if k != "per_fold"},
        "embedding": {"path": str(EMB_PATH.relative_to(C.PART_C)), "sha256": emb_sha, "encoder": "roberta-base",
                      "revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b", "reused_cache": True},
        "head_training": {k: v for k, v in CFG.__dict__.items() if k != "conditions"},
        "conditions": {k: list(v) for k, v in TF.CONDITIONS.items()},
        "early_stopping": "stylo_kit.cv.iter_fold_splits: first split of GroupKFold(5, shuffle=True, random_state=42) inside outer train",
        "leakage": {"L2_featurizer_train_only_and_disjoint_splits": True, "L5_permuted_label_BA": perm_mean},
        "n_boot": N_BOOT, "runtime_sec": {"heads": t_heads, "total": time.time() - t_start}, "smoke": SMOKE,
    })
    print(perf[["ba_mean", "ba_std", "oof_ba", "dBA_vs_T0_pp"]].round(4).to_string(), flush=True)
    print(f"完成，總時間 {time.time() - t_start:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
