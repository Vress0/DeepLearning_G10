"""plots.py — Transformer × 文體融合實驗的圖表（300 DPI PNG；與 CP2 相同的視覺風格）。"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.transforms import blended_transform_factory

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3282a"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": ["Arial", "PingFang TC", "Arial Unicode MS", "DejaVu Sans"], "axes.unicode_minus": False,
    "axes.edgecolor": "#444444", "axes.labelcolor": TEXT, "axes.titleweight": "semibold", "axes.titlesize": 12,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})
FAMILY = {"Transformer": CAT[0], "Transformer + 文體": CAT[2], "CP2 TF-IDF（參考）": MUTED}


def save(fig, d, name):
    p = Path(d) / f"{name}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_performance(tbl: pd.DataFrame, chance: float, d, name):
    """tbl：index＝條件；欄位 label、family、BA 各折 fold0..4、ba_mean、ba_std、f1_mean、f1_std。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * len(tbl) + 1.8), sharey=True)
    for ax, (m, title) in zip(axes, [("ba", "Balanced Accuracy"), ("f1", "Macro F1")]):
        ys = np.arange(len(tbl))[::-1]
        for yi, (k, r) in zip(ys, tbl.iterrows()):
            col = FAMILY[r["family"]]
            ax.barh(yi, r[f"{m}_mean"], height=0.62, color=col, zorder=2)
            ax.errorbar(r[f"{m}_mean"], yi, xerr=r[f"{m}_std"], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
            pts = np.array([r[f"{m}_fold{i}"] for i in range(5)])
            ax.scatter(pts, yi + np.linspace(-0.18, 0.18, 5), s=12, color="white", edgecolor=TEXT, linewidth=0.7, zorder=4)
            ax.text(max(r[f"{m}_mean"] + r[f"{m}_std"], pts.max()) + 0.008, yi,
                    f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}", va="center", fontsize=8.5, color=TEXT)
        ax.axvline(chance, color=TEXT2, ls="--", lw=1)
        ax.text(chance + 0.004, -0.8, f"隨機 1/18 = {chance:.3f}", fontsize=8, color=TEXT2, va="center")
        ax.set_ylim(-1.1, len(tbl) - 0.5)
        ax.set_xlim(0, (tbl[f"{m}_mean"] + tbl[f"{m}_std"]).max() + 0.13)
        ax.grid(axis="x")
        ax.set_title(title, loc="left")
        ax.set_yticks(ys, tbl["label"])
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY.values()], FAMILY.keys(), loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("凍結 RoBERTa embedding × 文體特徵：5-Fold GroupKFold（與 CP2 相同切分）", x=0.01, ha="left",
                 fontweight="semibold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, d, name)


def plot_fold_lines(piv: pd.DataFrame, d, name):
    """piv：index＝fold，columns＝條件（依序）。"""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(piv.shape[1])
    for k, row in piv.iterrows():
        ax.plot(x, row.values, color=MUTED, lw=1.2, marker="o", ms=4)
        ax.text(x[-1] + 0.08, row.values[-1], f"Fold {k}", fontsize=7.5, color=TEXT2, va="center")
    ax.plot(x, piv.mean().values, color=CAT[0], lw=2.2, marker="o", ms=7, label="5 折平均")
    for xi, v in zip(x, piv.mean().values):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, piv.columns)
    ax.set_ylabel("Balanced Accuracy")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("各折配對比較（灰線＝同一折）", loc="left")
    fig.tight_layout()
    return save(fig, d, name)


def plot_improvement(imp: pd.DataFrame, d, name):
    imp = imp.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(imp) + 1.5))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    allfd = []
    for i, r in imp.iterrows():
        fd = [float(v) for v in str(r["fold_diffs_pp"]).split(";")]
        allfd += fd
        col = CAT[2] if r["ci95_low_pp"] > 0 else (CAT[7] if r["ci95_high_pp"] < 0 else TEXT2)
        ax.plot([r["ci95_low_pp"], r["ci95_high_pp"]], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.scatter(r["oof_diff_pp"], i, s=55, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter(fd, [i - 0.22] * len(fd), s=10, color=TEXT2, marker="|")
        ax.text(1.02, i, f"{r['oof_diff_pp']:+.2f}  [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]  "
                         f"{r['folds_improved']}/5 折  {r['verdict']}", transform=tr, va="center", fontsize=8.5)
    ax.text(1.02, len(imp) - 0.45, "OOF 差異（pp） [95% CI]  改善折數  判定", transform=tr, fontsize=8, color=TEXT2)
    ax.axvline(0, color=TEXT, lw=1)
    lo = min(imp["ci95_low_pp"].min(), min(allfd), -1) - 0.8
    hi = max(imp["ci95_high_pp"].max(), max(allfd), 1) + 0.8
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, len(imp) - 0.1)
    ax.set_yticks(range(len(imp)), imp["comparison"])
    ax.set_xlabel("Balanced Accuracy 差異（百分點；後者 − 前者）")
    ax.grid(axis="x")
    ax.set_title("成對比較（點：OOF；線：prompt bootstrap 95% CI；刻線：各折）", loc="left", fontsize=11)
    fig.subplots_adjust(left=0.32, right=0.66)
    return save(fig, d, name)


def plot_confusion(cm: pd.DataFrame, title, breaks, d, name):
    m = cm.to_numpy().astype(float)
    norm = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=max(0.6, norm.max()))
    n = len(cm)
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.05 or i == j:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.35 else TEXT)
    for b in breaks:
        ax.axhline(b - 0.5, color="#444444", lw=0.9); ax.axvline(b - 0.5, color="#444444", lw=0.9)
    ax.set_xticks(range(n), cm.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), cm.index, fontsize=8)
    ax.set_xlabel("預測模型"); ax.set_ylabel("真實模型")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("佔真實類別比例"); cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, d, name)


def plot_confusion_delta(a: pd.DataFrame, b: pd.DataFrame, title, breaks, d, name):
    A = a.to_numpy() / a.to_numpy().sum(1, keepdims=True)
    B = b.to_numpy() / b.to_numpy().sum(1, keepdims=True)
    D = (B - A) * 100
    lim = max(5, np.abs(D).max())
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(D, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    n = len(D)
    for i in range(n):
        for j in range(n):
            if abs(D[i, j]) >= 2:
                ax.text(j, i, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(D[i, j]) > lim * 0.6 else TEXT)
    for bk in breaks:
        ax.axhline(bk - 0.5, color="#444444", lw=0.9); ax.axvline(bk - 0.5, color="#444444", lw=0.9)
    ax.set_xticks(range(n), a.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), a.index, fontsize=8)
    ax.set_xlabel("預測模型"); ax.set_ylabel("真實模型")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("百分點差異"); cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, d, name)


def plot_recall_heatmap(recall: pd.DataFrame, d, name):
    fig, ax = plt.subplots(figsize=(1.05 * recall.shape[1] + 3.4, 7.6))
    im = ax.imshow(recall.to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(recall.shape[0]):
        for j in range(recall.shape[1]):
            v = recall.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(recall.shape[1]), recall.columns, fontsize=8.5)
    ax.set_yticks(range(recall.shape[0]), recall.index, fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("召回率（OOF）"); cb.outline.set_visible(False)
    ax.set_title("18 個模型的召回率", loc="left")
    fig.tight_layout()
    return save(fig, d, name)


def plot_seed_variation(per_seed: pd.DataFrame, order, d, name):
    """per_seed：condition、fold、seed、balanced_accuracy；ensemble 另外以菱形標示。"""
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.25
    for ci, cond in enumerate(order):
        sub = per_seed[per_seed.condition == cond]
        for k in range(5):
            s = sub[(sub.fold == k) & (sub.seed != "ensemble")].balanced_accuracy
            e = sub[(sub.fold == k) & (sub.seed == "ensemble")].balanced_accuracy
            x = k + (ci - 1) * width
            ax.scatter([x] * len(s), s, s=14, color=CAT[[0, 2, 1][ci]], alpha=0.7, zorder=2,
                       label=f"{cond.split('_')[0]}（各 seed）" if k == 0 else None)
            ax.scatter([x], e, s=50, marker="D", facecolor="white", edgecolor=CAT[[0, 2, 1][ci]], zorder=3,
                       label=f"{cond.split('_')[0]}（3 seed 平均機率）" if k == 0 else None)
    ax.set_xticks(range(5), [f"Fold {k}" for k in range(5)])
    ax.set_ylabel("Balanced Accuracy")
    ax.grid(axis="y")
    ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    ax.set_title("隨機種子造成的變異", loc="left")
    fig.tight_layout()
    return save(fig, d, name)
