"""Checkpoint 2｜C 部分簡報專用圖表（figures_slides/）。

- 只讀取既有實驗輸出的 CSV（CP2 results/、Transformer fusion results/），不讀原始文章、不重新訓練或重新計算任何統計量。
- 不覆寫任何既有檔案；輸出只寫入本資料夾的 figures_slides/。
- 樣式沿用 Checkpoint 1（C_stylometric_analysis/make_slide_figures.py）的色票與字型；
  圖的尺寸依投影片上的實際放置大小設計，放上投影片後圖中文字約 9–11 pt。
- 執行：../../C_stylometric_analysis/.venv/bin/python make_slide_figures_cp2.py（在本資料夾內）
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
FP = HERE.parents[1]
CP2 = FP / "C_checkpoint2_feature_engineering" / "results"
TFR = FP / "C_transformer_fusion" / "results"
OUT = HERE / "figures_slides"
OUT.mkdir(exist_ok=True)

# ---- 樣式：與 Checkpoint 1 相同色票 ----
NAVY, MID_BLUE, LIGHT_BLUE, GRAY, LIGHT_GRAY, ACCENT = "#1F3A5F", "#3E6FA8", "#A9C4E6", "#6B6B6B", "#D9D9D9", "#D98E04"
INK = "#222222"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": ["Arial", "PingFang TC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False, "axes.edgecolor": "#444444", "axes.labelcolor": INK,
    "axes.titleweight": "semibold", "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "xtick.color": "#333333", "ytick.color": "#333333", "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9.5, "axes.grid": False, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", f"figures_slides/{name}.png/.svg")


# =====================================================================
# P1｜七大特徵群組：CP1 沿用 vs CP2 新增
# =====================================================================
fd = pd.read_csv(CP2 / "feature_definitions_cp2.csv", encoding="utf-8-sig")
assert len(fd) == 122 and (fd.source == "CP1").sum() == 94
cnt = fd.groupby(["group_zh", "source"]).size().unstack(fill_value=0)[["CP1", "CP2 新增"]]
cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]           # 由下而上：少 → 多
fig, ax = plt.subplots(figsize=(3.75, 2.6))
y = np.arange(len(cnt))
ax.barh(y, cnt["CP1"], color=NAVY, height=0.62, label=f"CP1 沿用（{cnt['CP1'].sum()}）")
ax.barh(y, cnt["CP2 新增"], left=cnt["CP1"], color=LIGHT_BLUE, height=0.62,
        edgecolor="white", linewidth=1.5, label=f"CP2 新增（{cnt['CP2 新增'].sum()}）")
for i, (a, b) in enumerate(cnt.to_numpy()):
    ax.text(a + b + 0.8, i, f"{a + b}" + (f"（+{b}）" if b else ""), va="center", fontsize=9.5, color=INK)
ax.set_yticks(y, cnt.index)
ax.set_xlim(0, 58)
ax.set_xlabel("特徵數")
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", ncol=1, handlelength=1.0, fontsize=9, borderaxespad=0.1)
save(fig, "p1_feature_groups_94_to_122")

# =====================================================================
# P3｜消融實驗：6 個主要實驗的 BA（5 折）＋ E2 → E4 逐折配對
# =====================================================================
pf = pd.read_csv(CP2 / "per_fold_scores_vs_baseline.csv", encoding="utf-8-sig").set_index("experiment")
folds = [f"BA_fold{k}" for k in range(5)]
EXPS = ["E1", "E2", "E3", "E4", "E5a", "E5b"]
LAB = {"E1": "E1\nWord", "E2": "E2\nWord+Char\n(Baseline)", "E3": "E3\n僅文體",
       "E4": "E4\n融合", "E5a": "E5a\n融合+MI\n篩選", "E5b": "E5b\n融合+η²\n篩選"}
COL = {"E1": LIGHT_GRAY, "E2": GRAY, "E3": LIGHT_BLUE, "E4": NAVY, "E5a": LIGHT_BLUE, "E5b": LIGHT_BLUE}
CHANCE = 100 / 18

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 3.55), gridspec_kw={"width_ratios": [2.0, 1], "wspace": 0.30})
x = np.arange(len(EXPS))
for i, e in enumerate(EXPS):
    v = pf.loc[e, folds].to_numpy(float) * 100
    ax.bar(i, v.mean(), width=0.66, color=COL[e], zorder=2)
    ax.scatter(i + np.linspace(-0.16, 0.16, 5), v, s=12, facecolor="white", edgecolor=INK, linewidth=0.6, zorder=3)
    ax.text(i, v.max() + 0.8, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=10,
            color=NAVY if e == "E4" else INK, fontweight="bold" if e in ("E2", "E4") else "normal")
ax.axhline(CHANCE, color=GRAY, linewidth=0.8, linestyle="--", zorder=1)
ax.text(5.42, CHANCE + 0.6, "隨機 1/18", ha="right", va="bottom", fontsize=8.5, color=GRAY)
ax.set_xticks(x, [LAB[e] for e in EXPS], fontsize=9)
ax.set_ylim(0, 43)
ax.set_ylabel("Balanced Accuracy（%）")
ax.grid(axis="y"); ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
ax.set_title("6 個主要實驗（長條＝5 折平均，白點＝各折）", loc="left", fontsize=10.5)

# 右：E2 → E4 逐折配對（線段只比較同一折，縱軸只放大 30–40% 範圍）
e2, e4 = pf.loc["E2", folds].to_numpy(float) * 100, pf.loc["E4", folds].to_numpy(float) * 100
for k in range(5):
    bx.plot([0, 1], [e2[k], e4[k]], color=MID_BLUE, linewidth=1.3, marker="o", markersize=4.5, zorder=3)
# 右側標籤：Fold 1 與 Fold 4 的 E4 分數相同（0.3852），以引導線錯開，避免重疊
order = np.argsort(e4)
ys = e4[order].copy()
for j in range(1, len(ys)):
    ys[j] = max(ys[j], ys[j - 1] + 0.72)
ys -= (ys.mean() - e4.mean()) * 0.6
for j, k in enumerate(order):
    bx.plot([1.03, 1.16], [e4[k], ys[j]], color=LIGHT_GRAY, linewidth=0.7)
    bx.text(1.19, ys[j], f"Fold {k}　+{e4[k] - e2[k]:.2f}", va="center", fontsize=8.6, color=INK)
bx.set_xlim(-0.25, 2.05)
bx.set_xticks([0, 1], ["E2", "E4"])
bx.set_ylim(30, 40.5)
bx.grid(axis="y"); bx.set_axisbelow(True)
bx.tick_params(axis="x", length=0)
bx.set_ylabel("BA（%，縱軸放大）", fontsize=9.5)
bx.set_title("E2 → E4 逐折配對（pp）", loc="left", fontsize=10.5)
save(fig, "p3_ablation_ba_and_paired_folds")

# =====================================================================
# P4a｜文體群組重要性（E4 融合模型中打亂群組後 BA 下降，5 折平均 ± SD）
# =====================================================================
pi = pd.read_csv(CP2 / "stylo_group_permutation_importance.csv", encoding="utf-8-sig")
g = pi[(pi.experiment == "E4") & (pi.group != "ALL_STYLO")].groupby("group_zh").ba_drop_mean.agg(["mean", "std"]) * 100
g = g.sort_values("mean")
fig, ax = plt.subplots(figsize=(5.0, 2.65))
y = np.arange(len(g))
cols = [NAVY if n == "Unicode 字形" else (MID_BLUE if n == "功能詞" else LIGHT_BLUE) for n in g.index]
ax.barh(y, g["mean"], xerr=g["std"], color=cols, height=0.62, error_kw={"elinewidth": 0.8, "capsize": 2.5, "ecolor": GRAY})
for i, (m, s) in enumerate(g.to_numpy()):
    ax.text(m + s + 0.35, i, f"{m:.1f}", va="center", fontsize=10, color=INK)
ax.set_yticks(y, g.index)
ax.axvline(0, color="#444444", linewidth=0.8)
ax.set_xlim(-0.8, 16.5)
ax.set_xlabel("打亂該群組後 BA 下降（pp，5 折平均 ± SD）")
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
save(fig, "p4_stylo_group_permutation_E4")

# =====================================================================
# P4b｜加入文體特徵前後：TF-IDF（E2 → E4）與凍結 RoBERTa（T0 → T1）
# =====================================================================
ps = pd.read_csv(TFR / "performance_summary.csv", encoding="utf-8-sig").set_index("key")
bf = [f"ba_fold{k}" for k in range(5)]
pairs = [("Word + Char TF-IDF", "E2", "E4"), ("凍結 RoBERTa", "T0_transformer", "T1_transformer_stylo122")]
fig, ax = plt.subplots(figsize=(4.0, 2.75))
w = 0.34
for i, (name, a, b) in enumerate(pairs):
    for j, (key, col, lab) in enumerate([(a, LIGHT_GRAY, "不加文體"), (b, NAVY, "＋文體特徵（122 個）")]):
        v = ps.loc[key, bf].to_numpy(float) * 100
        xx = i + (j - 0.5) * (w + 0.04)
        ax.bar(xx, v.mean(), width=w, color=col, zorder=2, label=lab if i == 0 else None)
        ax.scatter(xx + np.linspace(-0.09, 0.09, 5), v, s=11, facecolor="white", edgecolor=INK, linewidth=0.6, zorder=3)
        ax.text(xx, v.max() + 0.5, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=10,
                color=NAVY if j else INK, fontweight="bold" if j else "normal")
    d = (ps.loc[b, bf].to_numpy(float) - ps.loc[a, bf].to_numpy(float)) * 100
    ax.text(i, 46.3, f"+{d.mean():.2f} pp（{(d > 0).sum()}/5 折）", ha="center", va="center", fontsize=9.5, color=NAVY)
ax.set_xticks([0, 1], [p[0] for p in pairs], fontsize=10)
ax.set_ylim(0, 49)
ax.set_ylabel("Balanced Accuracy（%）")
ax.grid(axis="y"); ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
ax.legend(loc="lower center", ncol=2, handlelength=1.2, bbox_to_anchor=(0.5, 1.0))
save(fig, "p4_stylo_gain_tfidf_vs_roberta")
