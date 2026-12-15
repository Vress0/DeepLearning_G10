"""plots_stack.py — Stacking 實驗專用圖（其餘圖沿用 ../C_transformer_fusion/plots.py 的函式與樣式）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "C_transformer_fusion"))
from plots import CAT, TEXT, TEXT2, save  # noqa: E402  （同時套用相同的 rcParams）

COLORS = {"S1_tfidf_stylo": CAT[0], "S2_roberta_stylo": CAT[1], "S3_soft_vote": CAT[2], "S4_weighted_vote": CAT[2],
          "S5_stacking_lr": CAT[2]}
FAMILY = {"單一模型": CAT[0], "單一模型（RoBERTa）": CAT[1], "融合（S3–S5）": CAT[2]}


def plot_methods(perf, methods, label, chance, d, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.62 * len(methods) + 1.8), sharey=True)
    for ax, (m, title) in zip(axes, [("ba", "Balanced Accuracy"), ("f1", "Macro F1")]):
        ys = np.arange(len(methods))[::-1]
        for yi, key in zip(ys, methods):
            r = perf.loc[key]
            ax.barh(yi, r[f"{m}_mean"], height=0.62, color=COLORS[key], zorder=2)
            ax.errorbar(r[f"{m}_mean"], yi, xerr=r[f"{m}_std"], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
            pts = np.array([r[f"{m}_fold{i}"] for i in range(5)])
            ax.scatter(pts, yi + np.linspace(-0.18, 0.18, 5), s=12, color="white", edgecolor=TEXT, linewidth=0.7, zorder=4)
            ax.text(max(r[f"{m}_mean"] + r[f"{m}_std"], pts.max()) + 0.008, yi,
                    f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}", va="center", fontsize=8.5, color=TEXT)
        ax.axvline(chance, color=TEXT2, ls="--", lw=1)
        ax.text(chance + 0.004, -0.8, f"隨機 1/18 = {chance:.3f}", fontsize=8, color=TEXT2, va="center")
        ax.set_ylim(-1.1, len(methods) - 0.5)
        ax.set_xlim(0, (perf.loc[methods, f"{m}_mean"] + perf.loc[methods, f"{m}_std"]).max() + 0.13)
        ax.grid(axis="x")
        ax.set_title(title, loc="left")
        ax.set_yticks(ys, [label[k] for k in methods])
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY.values()], FAMILY.keys(), loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("Stacking 實驗：5-Fold GroupKFold（與 CP2 相同切分；點＝各折，誤差線＝±1 SD）", x=0.01, ha="left",
                 fontweight="semibold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, d, name)


def plot_weights(meta_tbl, d, name):
    """每個外層 fold 在 meta-train 上選出的 S4 權重 w（S1 的比重）與 S5 的 C。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    k = meta_tbl["fold"].to_numpy()
    ax = axes[0]
    ax.bar(k, meta_tbl["w_S1（S4）"], color=CAT[2], width=0.6)
    for x, v in zip(k, meta_tbl["w_S1（S4）"]):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.axhline(0.5, color=TEXT2, ls="--", lw=1)
    ax.text(4.45, 0.51, "等權重 0.5", fontsize=8, color=TEXT2, ha="right", va="bottom")
    ax.set_ylim(0, 1.05); ax.set_xticks(k, [f"Fold {i}" for i in k]); ax.set_ylabel("w（S1 TF-IDF＋文體的權重）")
    ax.set_title("S4：內層選出的權重", loc="left", fontsize=10.5); ax.grid(axis="y")
    ax = axes[1]
    ax.scatter(k, meta_tbl["meta C（S5）"], s=60, color=CAT[2], zorder=3)
    for x, v in zip(k, meta_tbl["meta C（S5）"]):
        ax.annotate(f"{v:g}", (x, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(5e-4, 300)
    ax.set_xticks(k, [f"Fold {i}" for i in k]); ax.set_ylabel("C（S5 meta-classifier）")
    ax.set_title("S5：內層選出的正則化強度", loc="left", fontsize=10.5); ax.grid(axis="y")
    fig.tight_layout()
    return save(fig, d, name)


def _spread(vals, gap):
    """把標籤的 y 位置往外推開，避免重疊（保持原順序）。"""
    order = np.argsort(vals)
    out = np.array(vals, float)[order]
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    res = np.empty_like(out)
    res[order] = out
    return res


def plot_fold_lines(piv, d, name):
    """各折配對折線（灰）＋5 折平均（藍）；折標籤自動錯開、平均值標籤加白底。"""
    from plots import MUTED
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(piv.shape[1])
    for _, row in piv.iterrows():
        ax.plot(x, row.values, color=MUTED, lw=1.2, marker="o", ms=4)
    span = np.nanmax(piv.values) - np.nanmin(piv.values)
    ys = _spread(piv.iloc[:, -1].values, span * 0.045)
    for (k, _), yv in zip(piv.iterrows(), ys):
        ax.text(x[-1] + 0.1, yv, f"Fold {k}", fontsize=7.5, color=TEXT2, va="center")
    mean = piv.mean().values
    ax.plot(x, mean, color=CAT[0], lw=2.2, marker="o", ms=7, label="5 折平均", zorder=3)
    for xi, v in zip(x, mean):
        last = xi == x[-1]
        ax.annotate(f"{v:.3f}", (xi, v), xytext=(-14 if last else 14, -3), textcoords="offset points",
                    ha="right" if last else "left", va="top",
                    fontsize=8.5, color=TEXT, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                    zorder=4)
    ax.set_xticks(x, piv.columns)
    ax.set_xlim(-0.3, x[-1] + 0.6)
    ax.set_ylabel("Balanced Accuracy")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("各折配對比較（灰線＝同一折）", loc="left")
    fig.tight_layout()
    return save(fig, d, name)
