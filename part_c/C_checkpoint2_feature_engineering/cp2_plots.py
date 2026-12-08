"""cp2_plots.py — Checkpoint 2 圖表（300 DPI PNG；白底、細線條、文字使用中性色，顏色只表達身分或數值）。"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


# 類別色（固定順序，不循環）；前三色在所有兩兩組合下皆通過色盲檢查
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3282a"])

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # 隱藏「找不到 semibold 字重」的無害訊息

FAMILY_COLOR = {"文字 TF-IDF": CAT[0], "僅文體特徵": CAT[1], "融合": CAT[2]}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": ["Arial", "PingFang TC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False, "axes.edgecolor": "#444444", "axes.labelcolor": TEXT,
    "axes.titleweight": "semibold", "axes.titlesize": 12, "axes.labelsize": 10,
    "xtick.color": "#333333", "ytick.color": "#333333", "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def save(fig, fig_dir: Path, name: str):
    p = Path(fig_dir) / f"{name}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def family_of(row) -> str:
    if row["uses_text"] and row["uses_stylo"]:
        return "融合"
    return "文字 TF-IDF" if row["uses_text"] else "僅文體特徵"


# ---------------------------------------------------------------------------
def plot_ablation(summary: pd.DataFrame, folds: pd.DataFrame, order: list[str], chance: float, fig_dir, name):
    """各實驗 Balanced Accuracy／Macro F1：長條＝5 折平均，誤差線＝±1 SD，點＝各折。"""
    s = summary.set_index("experiment").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.55 * len(order) + 1.6), sharey=True)
    for ax, (metric, title) in zip(axes, [("balanced_accuracy", "Balanced Accuracy"), ("macro_f1", "Macro F1")]):
        y = np.arange(len(order))[::-1]
        for yi, exp in zip(y, order):
            r = s.loc[exp]
            col = FAMILY_COLOR[r["family"]]
            ax.barh(yi, r[f"{metric}_mean"], height=0.62, color=col, alpha=0.9, zorder=2)
            ax.errorbar(r[f"{metric}_mean"], yi, xerr=r[f"{metric}_std"], fmt="none", ecolor=TEXT, elinewidth=1,
                        capsize=3, zorder=3)
            pts = folds.loc[folds.experiment == exp, metric].to_numpy()
            ax.scatter(pts, yi + np.linspace(-0.18, 0.18, len(pts)), s=12, color="white", edgecolor=TEXT,
                       linewidth=0.7, zorder=4)
            ax.text(max(r[f"{metric}_mean"] + r[f"{metric}_std"], pts.max()) + 0.008, yi,
                    f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f}", va="center", fontsize=8.5, color=TEXT)
        ax.axvline(chance, color=TEXT2, ls="--", lw=1, zorder=1)
        ax.text(chance + 0.004, -0.75, f"隨機 1/18 = {chance:.3f}", fontsize=8, color=TEXT2, va="center")
        ax.set_ylim(-1.05, len(order) - 0.5)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(s[f"{metric}_mean"] + s[f"{metric}_std"]) + 0.13)
        ax.grid(axis="x", zorder=0)
        ax.set_yticks(y, [f"{e}  {s.loc[e, 'name_zh']}" for e in order])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(handles, FAMILY_COLOR.keys(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("消融實驗：5-Fold GroupKFold（依 prompt_id）外層驗證分數", x=0.01, ha="left", fontweight="semibold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, fig_dir, name)


def plot_fold_lines(folds: pd.DataFrame, order: list[str], fig_dir, name):
    """同一折在不同實驗間的配對變化（所有實驗使用相同 fold）。"""
    piv = folds.pivot(index="fold", columns="experiment", values="balanced_accuracy")[order]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(order))
    for k, row in piv.iterrows():
        ax.plot(x, row.values, color=MUTED, lw=1.2, marker="o", ms=4, zorder=2)
        ax.text(x[-1] + 0.08, row.values[-1], f"Fold {k}", fontsize=7.5, color=TEXT2, va="center")
    ax.plot(x, piv.mean().values, color=CAT[0], lw=2.2, marker="o", ms=7, zorder=3, label="5 折平均")
    for xi, v in zip(x, piv.mean().values):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, order)
    ax.set_ylabel("Balanced Accuracy")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("各折配對比較（灰線＝同一折）", loc="left")
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_improvement(imp: pd.DataFrame, fig_dir, name):
    """特徵融合前後的 BA 差異：點＝OOF 差異，線＝prompt 層級 bootstrap 95% CI，小點＝各折差異。"""
    imp = imp.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 0.6 * len(imp) + 1.4))
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, r in imp.iterrows():
        col = CAT[2] if r["ci_low"] > 0 else (CAT[7] if r["ci_high"] < 0 else TEXT2)
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.scatter(r["oof_diff"], i, s=55, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        fd = [float(v) for v in str(r["fold_diffs"]).split(";")]
        ax.scatter(fd, [i - 0.22] * len(fd), s=10, color=TEXT2, zorder=2, marker="|")
        ax.text(1.02, i, f"{r['oof_diff']:+.3f}  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  {r['folds_improved']}/5 折",
                va="center", fontsize=8.5, color=TEXT, transform=tr)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_yticks(range(len(imp)), imp["comparison"])
    ax.set_xlabel("Balanced Accuracy 差異（後者 − 前者）")
    lo = min(imp["ci_low"].min(), min(min(float(v) for v in str(f).split(";")) for f in imp["fold_diffs"]), -0.02)
    hi = max(imp["ci_high"].max(), max(max(float(v) for v in str(f).split(";")) for f in imp["fold_diffs"]), 0.02)
    ax.set_xlim(lo - 0.01, hi + 0.01)
    ax.set_ylim(-0.7, len(imp) - 0.1)
    ax.text(1.02, len(imp) - 0.45, "OOF 差異  [95% CI]  改善折數", transform=tr, fontsize=8, color=TEXT2, va="center")
    ax.grid(axis="x")
    ax.set_title("特徵融合前後的改善幅度（點：OOF；線：prompt bootstrap 95% CI；刻線：各折）", loc="left", fontsize=11)
    fig.subplots_adjust(right=0.70, left=0.30)
    return save(fig, fig_dir, name)


def plot_confusion(cm: pd.DataFrame, title: str, provider_breaks: list[int], fig_dir, name, ba=None):
    """列正規化（每列＝真實類別的召回分布）。"""
    m = cm.to_numpy().astype(float)
    norm = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=max(0.6, norm.max()))
    n = len(cm)
    for i in range(n):
        for j in range(n):
            v = norm[i, j]
            if v >= 0.05 or i == j:
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.35 else TEXT)
    for b in provider_breaks:
        ax.axhline(b - 0.5, color="#444444", lw=0.9)
        ax.axvline(b - 0.5, color="#444444", lw=0.9)
    ax.set_xticks(range(n), cm.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), cm.index, fontsize=8)
    ax.set_xlabel("預測模型")
    ax.set_ylabel("真實模型")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("佔真實類別比例")
    cb.outline.set_visible(False)
    sub = f"（OOF，2,699 篇；格內數字為 %，<5% 不標示；BA = {ba:.3f}）" if ba is not None else ""
    ax.set_title(f"{title}{sub}", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_confusion_delta(cm_a: pd.DataFrame, cm_b: pd.DataFrame, title: str, provider_breaks, fig_dir, name):
    a = cm_a.to_numpy() / cm_a.to_numpy().sum(1, keepdims=True)
    b = cm_b.to_numpy() / cm_b.to_numpy().sum(1, keepdims=True)
    d = (b - a) * 100
    lim = max(5, np.abs(d).max())
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(d, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    n = len(d)
    for i in range(n):
        for j in range(n):
            if abs(d[i, j]) >= 2:
                ax.text(j, i, f"{d[i, j]:+.0f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(d[i, j]) > lim * 0.6 else TEXT)
    for bk in provider_breaks:
        ax.axhline(bk - 0.5, color="#444444", lw=0.9)
        ax.axvline(bk - 0.5, color="#444444", lw=0.9)
    ax.set_xticks(range(n), cm_a.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), cm_a.index, fontsize=8)
    ax.set_xlabel("預測模型")
    ax.set_ylabel("真實模型")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("百分點差異")
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_recall_heatmap(recall: pd.DataFrame, fig_dir, name):
    """各模型召回率 × 實驗。"""
    fig, ax = plt.subplots(figsize=(1.0 * recall.shape[1] + 3.2, 7.6))
    im = ax.imshow(recall.to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(recall.shape[0]):
        for j in range(recall.shape[1]):
            v = recall.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(recall.shape[1]), recall.columns)
    ax.set_yticks(range(recall.shape[0]), recall.index, fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("召回率（OOF）")
    cb.outline.set_visible(False)
    ax.set_title("18 個模型的召回率（各實驗 OOF 預測）", loc="left")
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_provider_vs_model(summary: pd.DataFrame, order, fig_dir, name):
    s = summary.set_index("experiment").loc[order]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(order))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, s["balanced_accuracy_mean"], w, color=CAT[0], label="模型層級（18 類）BA")
    b2 = ax.bar(x + w / 2 + 0.01, s["provider_balanced_accuracy_mean"], w, color=CAT[1],
                label="提供者層級（6 類）BA：把預測對應到提供者")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}",
                    ha="center", fontsize=8, color=TEXT)
    ax.axhline(1 / 18, color=TEXT2, ls="--", lw=0.9)
    ax.axhline(1 / 6, color=TEXT2, ls=":", lw=0.9)
    ax.text(len(order) - 0.5, 1 / 18, "1/18", fontsize=7.5, color=TEXT2, va="bottom", ha="right")
    ax.text(len(order) - 0.5, 1 / 6, "1/6", fontsize=7.5, color=TEXT2, va="bottom", ha="right")
    ax.set_xticks(x, order)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Balanced Accuracy（5 折平均）")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("提供者層級 vs. 模型層級辨識", loc="left")
    fig.tight_layout()
    return save(fig, fig_dir, name)


GROUP_ORDER = ["unicode_glyph", "punctuation_rate", "lexical", "function_words", "sentence", "length",
               "format_typography"]


def group_colors(labels_zh: dict) -> dict:
    return {g: CAT[i] for i, g in enumerate(GROUP_ORDER)}


def plot_coef_importance(imp: pd.DataFrame, labels_zh: dict, fig_dir, name, top=25):
    """E3（僅文體特徵）標準化係數：每個特徵在 18 類上的平均 |係數|，5 折平均 ± SD。"""
    d = imp.head(top).iloc[::-1]
    gc = group_colors(labels_zh)
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * top + 1.4))
    y = np.arange(len(d))
    ax.barh(y, d["mean_abs_coef"], xerr=d["std_abs_coef"], color=[gc[g] for g in d["group"]], height=0.66,
            error_kw=dict(ecolor=TEXT2, elinewidth=0.8, capsize=2))
    ax.set_yticks(y, d["feature"], fontsize=8.5)
    ax.set_xlabel("平均 |標準化係數|（18 類平均，5 折平均 ± SD）")
    ax.grid(axis="x")
    used = [g for g in GROUP_ORDER if g in set(d["group"])]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=gc[g]) for g in used], [labels_zh[g] for g in used],
              loc="lower right", fontsize=8.5, title="特徵群組", title_fontsize=8.5)
    ax.set_title(f"文體特徵重要性：E3 Logistic Regression 係數（前 {top} 名）", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_coef_heatmap(coef: pd.DataFrame, fig_dir, name):
    """特徵 × 模型 的平均標準化係數（正＝提高該模型機率）。"""
    lim = np.abs(coef.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(coef) + 2.4))
    im = ax.imshow(coef.to_numpy(), cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(coef.shape[1]), coef.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(coef.shape[0]), coef.index, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("標準化係數（5 折平均）")
    cb.outline.set_visible(False)
    ax.set_title("各模型依賴哪些文體特徵（E3 係數；紅＝提高該模型機率，藍＝降低）", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_group_importance(perm: pd.DataFrame, ablation: pd.DataFrame, labels_zh: dict, fig_dir, name):
    """左：E3 群組置換重要性；中：E4（融合）群組置換重要性；右：E3 移除群組後重新訓練的 BA 下降。"""
    panels = [
        (perm[perm.experiment == "E3"], "ba_drop_mean", "E3 僅文體：打亂群組後 BA 下降"),
        (perm[perm.experiment == "E4"], "ba_drop_mean", "E4 融合：打亂群組後 BA 下降"),
        (ablation, "ba_drop_mean", "E3 移除群組並重新訓練：BA 下降"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    groups = GROUP_ORDER + ["ALL_STYLO"]
    lab = {**labels_zh, "ALL_STYLO": "全部文體特徵"}
    for ax, (d, col, title) in zip(axes, panels):
        agg = d.groupby("group")[col].agg(["mean", "std"]).reindex(groups)
        y = np.arange(len(groups))[::-1]
        colors = [CAT[i] if g != "ALL_STYLO" else TEXT2 for i, g in enumerate(groups)]
        ax.barh(y, agg["mean"].fillna(0), xerr=agg["std"].fillna(0), color=colors, height=0.62,
                error_kw=dict(ecolor=TEXT2, elinewidth=0.8, capsize=2))
        for yi, (g, r) in zip(y, agg.iterrows()):
            if pd.notna(r["mean"]):
                ax.text(max(r["mean"], 0) + (r["std"] if pd.notna(r["std"]) else 0) + 0.003, yi,
                        f"{r['mean']:+.3f}", va="center", fontsize=8, color=TEXT)
            else:
                ax.text(0.001, yi, "（未做：移除全部＝無特徵）", va="center", fontsize=7.5, color=TEXT2)
        ax.axvline(0, color=TEXT, lw=0.8)
        ax.set_yticks(y, [lab[g] for g in groups])
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="x")
        ax.set_xlabel("Balanced Accuracy 下降（5 折平均 ± SD）")
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_selection_frequency(freq: pd.DataFrame, fig_dir, name, top=30):
    d = freq.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.barh(y - 0.2, d["E5a_MI"], height=0.38, color=CAT[0], label="E5a：MI 高於打亂標籤基準")
    ax.barh(y + 0.2, d["E5b_eta"], height=0.38, color=CAT[1], label="E5b：η²_model > η²_prompt")
    ax.set_yticks(y, d.index, fontsize=8)
    ax.set_xticks(range(6))
    ax.set_xlabel("在 5 個外層訓練折中被選入的次數")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x")
    ax.set_title("折內特徵篩選結果（每折只用訓練資料篩選）", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_weight_sensitivity(ws: pd.DataFrame, ref_ba: float, fig_dir, name):
    agg = ws.groupby("stylo_weight")["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.errorbar(agg["stylo_weight"], agg["mean"], yerr=agg["std"], color=CAT[2], lw=2, marker="o", ms=7,
                capsize=3, label="E4（Word + Char + 文體）")
    ax.axhline(ref_ba, color=CAT[0], ls="--", lw=1.4, label=f"E2（Word + Char）= {ref_ba:.3f}")
    for _, r in agg.iterrows():
        ax.annotate(f"{r['mean']:.3f}", (r["stylo_weight"], r["mean"]), xytext=(9, 5), textcoords="offset points", fontsize=8)
    lo = min(ref_ba, (agg["mean"] - agg["std"]).min()) - 0.01
    hi = (agg["mean"] + agg["std"]).max() + 0.01
    ax.set_ylim(lo, hi)
    ax.set_xscale("log", base=2)
    ax.set_xticks(agg["stylo_weight"], [f"{w:g}" for w in agg["stylo_weight"]])
    ax.set_xlabel("文體區塊權重乘數（1 = 預設：區塊範數與 TF-IDF 相當）")
    ax.set_ylabel("Balanced Accuracy（5 折平均 ± SD）")
    ax.grid(axis="y")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("融合權重敏感度（事後分析，不用於選模）", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, fig_dir, name)


def plot_confusion_vs_similarity(pairs: pd.DataFrame, rho_tbl: pd.DataFrame, fig_dir, name, label_top=5):
    """153 個模型對：CP1 文體輪廓相關（x） vs. 雙向混淆率（y）；左 E3（僅文體）、右 E4（融合）。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, k in zip(axes, ["E3", "E4"]):
        col = f"confusion_rate_{k}"
        for same, c, lab in [(True, CAT[0], "同提供者"), (False, CAT[1], "跨提供者")]:
            d = pairs[pairs.same_provider == same]
            ax.scatter(d.cp1_profile_r, d[col] * 100, s=26, color=c, alpha=0.85, edgecolor="white", linewidth=0.8,
                       label=f"{lab}（{len(d)} 對）", zorder=3)
        top = pairs.sort_values(col, ascending=False).head(label_top).reset_index(drop=True)
        lines = []
        for n, r in top.iterrows():
            ax.annotate(str(n + 1), (r.cp1_profile_r, r[col] * 100), fontsize=7.5, color=TEXT, fontweight="bold",
                        xytext=(-9 if n % 2 == 0 else 5, 2), textcoords="offset points", ha="center")
            lines.append(f"{n + 1}. {r.model_a} / {r.model_b}（{r[col] * 100:.1f}%）")
        ax.text(0.02, 0.62, "混淆率前 5 名：\n" + "\n".join(lines), transform=ax.transAxes, fontsize=7.5, color=TEXT,
                va="top", ha="left")
        rho = rho_tbl[(rho_tbl.experiment == k) & (rho_tbl.subset == "全部 153 對")].spearman_rho.iloc[0]
        ax.set_title(f"{k}：Spearman ρ = {rho:.2f}（153 對）", loc="left", fontsize=10.5)
        ax.set_xlabel("CP1 文體輪廓相關 profile_r")
        ax.set_ylabel("雙向混淆率（%）")
        ax.grid(True)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("模型越相似越容易混淆嗎？CP1 文體相似度 vs. CP2 OOF 混淆率", x=0.01, ha="left", fontweight="semibold")
    fig.tight_layout()
    return save(fig, fig_dir, name)
