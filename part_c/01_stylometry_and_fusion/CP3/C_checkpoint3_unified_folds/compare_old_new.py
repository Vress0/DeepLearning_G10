"""
compare_old_new.py — 舊 fold（CP2 GroupKFold）與統一 fold（Part D StratifiedGroupKFold）的分數與結論對照。

舊數字只從各資料夾已提交的結果檔讀取（不重跑、不修改）；新數字來自 results/cp2、fusion、stacking。
舊比較若原本沒有 verdict 欄，依 SUBMISSION_RULE.md 第 2 節同一規則補算。
"""
from __future__ import annotations

import cp3_common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402

OLD_CP2, OLD_TF, OLD_ST = C.CP2_DIR / "results", C.TF_DIR / "results", C.ST_DIR / "results"
NEW = C.RESULTS


def scores() -> pd.DataFrame:
    rows = []
    o = pd.read_csv(OLD_CP2 / "experiment_summary.csv").set_index("experiment")
    n = pd.read_csv(NEW / "cp2" / "experiment_summary.csv").set_index("experiment")
    for k in n.index:
        rows.append({"stage": "CP2", "key": k, "name": n.loc[k, "name_zh"],
                     "old_ba_mean": o.loc[k, "balanced_accuracy_mean"], "old_ba_std": o.loc[k, "balanced_accuracy_std"],
                     "old_oof_ba": o.loc[k, "oof_balanced_accuracy"],
                     "new_ba_mean": n.loc[k, "balanced_accuracy_mean"], "new_ba_std": n.loc[k, "balanced_accuracy_std"],
                     "new_oof_ba": n.loc[k, "oof_balanced_accuracy"],
                     "new_ci95": f"[{n.loc[k, 'oof_ba_ci95_low']:.4f}, {n.loc[k, 'oof_ba_ci95_high']:.4f}]",
                     "new_fold_ba": ";".join(f"{n.loc[k, f'ba_fold{i}']:.4f}" for i in range(5))})
    o = pd.read_csv(OLD_TF / "performance_summary.csv").set_index("key")
    n = pd.read_csv(NEW / "fusion" / "performance_summary.csv").set_index("key")
    for k in ["T0_transformer", "T1_transformer_stylo122", "T2_transformer_stylo94"]:
        rows.append({"stage": "Fusion", "key": k, "name": n.loc[k, "label"],
                     "old_ba_mean": o.loc[k, "ba_mean"], "old_ba_std": o.loc[k, "ba_std"], "old_oof_ba": np.nan,
                     "new_ba_mean": n.loc[k, "ba_mean"], "new_ba_std": n.loc[k, "ba_std"], "new_oof_ba": n.loc[k, "oof_ba"],
                     "new_ci95": "", "new_fold_ba": ";".join(f"{n.loc[k, f'ba_fold{i}']:.4f}" for i in range(5))})
    o = pd.read_csv(OLD_ST / "performance_summary.csv").set_index("key")
    n = pd.read_csv(NEW / "stacking" / "performance_summary.csv").set_index("key")
    for k in n.index:
        rows.append({"stage": "Stacking", "key": k, "name": n.loc[k, "label"],
                     "old_ba_mean": o.loc[k, "ba_mean"], "old_ba_std": o.loc[k, "ba_std"], "old_oof_ba": o.loc[k, "oof_ba"],
                     "new_ba_mean": n.loc[k, "ba_mean"], "new_ba_std": n.loc[k, "ba_std"], "new_oof_ba": n.loc[k, "oof_ba"],
                     "new_ci95": f"[{n.loc[k, 'oof_ba_ci95_low']:.4f}, {n.loc[k, 'oof_ba_ci95_high']:.4f}]",
                     "new_fold_ba": ";".join(f"{n.loc[k, f'ba_fold{i}']:.4f}" for i in range(5))})
    t = pd.DataFrame(rows)
    t["diff_mean_pp"] = (t.new_ba_mean - t.old_ba_mean) * 100
    return t


def comparisons() -> pd.DataFrame:
    rows = []
    o = pd.read_csv(OLD_CP2 / "improvement_comparisons.csv")
    o_v = {(r["from"], r["to"]): (r["fold_diff_mean"] * 100, r["ci_low"] * 100, r["ci_high"] * 100, int(r["folds_improved"]),
                                  C.verdict(r["ci_low"] * 100, r["ci_high"] * 100, int(r["folds_improved"])))
           for _, r in o.iterrows()}
    for stage, old_path, new_path in [("CP2", None, NEW / "cp2" / "improvement_comparisons.csv"),
                                      ("Fusion", OLD_TF / "comparisons.csv", NEW / "fusion" / "comparisons.csv"),
                                      ("Stacking", OLD_ST / "comparisons.csv", NEW / "stacking" / "comparisons.csv")]:
        n = pd.read_csv(new_path)
        if old_path is not None:
            od = pd.read_csv(old_path)
            o_v.update({(r["from"], r["to"]): (r["fold_diff_mean_pp"], r["ci95_low_pp"], r["ci95_high_pp"],
                                               int(r["folds_improved"]), r["verdict"]) for _, r in od.iterrows()})
        for _, r in n.iterrows():
            old = o_v[(r["from"], r["to"])]
            rows.append({"stage": stage, "comparison": r["comparison"], "from": r["from"], "to": r["to"],
                         "old_diff_pp": old[0], "old_ci95_pp": f"[{old[1]:+.2f}, {old[2]:+.2f}]", "old_folds_improved": old[3],
                         "old_verdict": old[4],
                         "new_diff_pp": r["fold_diff_mean_pp"], "new_ci95_pp": f"[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]",
                         "new_folds_improved": int(r["folds_improved"]), "new_fold_diffs_pp": r["fold_diffs_pp"],
                         "new_verdict": r["verdict"]})
    t = pd.DataFrame(rows)
    t["verdict_changed"] = t.old_verdict != t.new_verdict
    t["sign_flipped"] = np.sign(t.old_diff_pp) != np.sign(t.new_diff_pp)
    return t


def plot(t: pd.DataFrame, path):
    t = t.drop_duplicates("key")
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.errorbar(x - 0.12, t.old_ba_mean, yerr=t.old_ba_std, fmt="o", color="#9aa5b1", capsize=3, label="old folds (CP2 GroupKFold)")
    ax.errorbar(x + 0.12, t.new_ba_mean, yerr=t.new_ba_std, fmt="o", color="#1f5f99", capsize=3, label="unified folds (Part D)")
    for i, r in enumerate(t.itertuples()):
        for v in map(float, r.new_fold_ba.split(";")):
            ax.plot(i + 0.12, v, ".", color="#1f5f99", alpha=0.35, ms=5)
    ax.axhline(1 / 18, color="#c44", lw=0.8, ls=":", label="chance 1/18")
    ax.set_xticks(x, [k.split("_")[0] for k in t.key])
    ax.set_ylabel("Balanced accuracy (5-fold mean ± SD)")
    ax.set_title("Part C: old folds vs unified folds")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    s, c = scores(), comparisons()
    s.to_csv(NEW / "old_vs_new_scores.csv", index=False, encoding="utf-8-sig")
    c.to_csv(NEW / "old_vs_new_comparisons.csv", index=False, encoding="utf-8-sig")
    C.FIGURES.mkdir(exist_ok=True)
    plot(s, C.FIGURES / "fig01_old_vs_new_ba.png")
    pd.set_option("display.width", 250)
    print(s[["stage", "key", "old_ba_mean", "new_ba_mean", "diff_mean_pp", "new_ba_std", "new_oof_ba"]].round(4).to_string(index=False))
    print(c[["stage", "comparison", "old_diff_pp", "old_verdict", "new_diff_pp", "new_ci95_pp", "new_folds_improved",
             "new_verdict", "verdict_changed"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
