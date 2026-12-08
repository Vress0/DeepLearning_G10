"""產生 Week 12 簡報專用圖表（figures_slides/）。

- 只讀取 analysis.ipynb 已輸出的 results/*.csv（不讀原始文章、不重新計算任何統計量）。
- 不覆寫 figures/ 內 11 張完整圖表。
- 圖的尺寸依投影片（13.333 × 7.5 吋）上的實際放置大小設計，放上投影片後圖中文字約 9–10 pt。
  圖內不放註腳，方法與資料說明寫在投影片文字中（見 make_slides.py、slide_content.md）。
- 執行：.venv/bin/python make_slide_figures.py（在 C_stylometric_analysis/ 內）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch, Rectangle
from scipy import stats

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

C_DIR = Path(__file__).resolve().parent
assert C_DIR.name == "C_stylometric_analysis"
RES, OUT = C_DIR / "results", C_DIR / "figures_slides"
OUT.mkdir(exist_ok=True)

# ---- 樣式：與 analysis.ipynb 相同色票 ----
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
DIV_CMAP = sns.diverging_palette(250, 15, s=75, l=45, center="light", as_cmap=True)

PROVIDER = {
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic", "claude-opus-4-8": "Anthropic", "claude-opus-5": "Anthropic", "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google", "gemini-3.7-flash": "Google", "gemini-3.8-flash": "Google",
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI", "gpt-5.6-terra": "OpenAI", "gpt-6-astra": "OpenAI",
    "glm-5.3": "ZAI", "glm-5.3-flash": "ZAI", "kimi-k3": "Moonshot AI", "qwen3.8-max": "Qwen",
}
MODEL_ORDER = list(PROVIDER)
BREAKS = [i for i in range(1, 18) if PROVIDER[MODEL_ORDER[i]] != PROVIDER[MODEL_ORDER[i - 1]]]

ZH = {  # 簡報用中文名稱；對照表見 slide_content.md 附錄 C
    "p_emdash": "Em dash「—」頻率", "p_emdash_tight": "緊貼 em dash「x—y」", "p_emdash_spaced": "空白 em dash「x — y」",
    "p_sq_straight": "直撇號 ' (U+0027)", "p_sq_curly": "彎撇號 ’ (U+2019)", "p_dq_curly": "彎雙引號 “ ” (U+201C/D)",
    "p_dq_straight": "直雙引號「\"」頻率", "p_colon": "冒號頻率", "p_semicolon": "分號頻率", "p_comma": "逗號頻率",
    "p_period": "句點頻率", "p_hyphen": "連字號頻率", "p_question": "問號頻率",
    "avg_word_len": "平均單字長度", "sent_len_mean": "平均句長", "sent_len_std": "句長標準差", "sent_len_cv": "句長變異係數",
    "sent_len_max": "最長句長度", "short_sent_share": "短句比例（≤10 詞）", "long_sent_share": "長句比例（≥35 詞）",
    "mattr50": "MATTR 詞彙多樣性", "ttr": "TTR 詞彙多樣性", "hapax_ratio": "只出現一次的詞比例",
    "function_word_share": "功能詞比例", "connective_rate": "轉折連接詞頻率", "n_sentences": "句子數",
    "n_words": "文章長度（詞數）", "capital_ratio": "大寫字母比例", "digit_per_100w": "數字頻率",
    "conj_start_share": "連接詞開頭句比例", "question_sent_share": "問句比例",
    "style_emdash": "Em dash 空白樣式（類別）", "style_apostrophe": "撇號字形（類別）", "fw_of": "功能詞 of 頻率",
}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", f"figures_slides/{name}.png/.svg")


doc = pd.read_csv(RES / "document_features.csv")          # 逐篇特徵值（不含原文）
pc = pd.read_csv(RES / "feature_prompt_controlled_tests.csv", index_col=0)
mi = pd.read_csv(RES / "feature_importance_mi.csv", index_col=0)
corr = pd.read_csv(RES / "feature_correlation.csv", index_col=0)
summ = pd.read_csv(RES / "model_feature_summary.csv")
assert len(doc) == 2699 and doc.model.nunique() == 18 and "text" not in doc.columns

# =====================================================================
# S1｜Unicode 字形選擇（對應 fig02）｜投影片放置約 7.2 × 3.9 吋
# =====================================================================
STYLE = {"style_apostrophe": "撇號／單引號", "style_dquote": "雙引號", "style_emdash": "Em dash「—」寫法"}
COLORS4 = [LIGHT_GRAY, NAVY, LIGHT_BLUE, ACCENT]
fig, axes = plt.subplots(1, 3, figsize=(8.0, 4.35), sharey=True)
for ax, (col, title) in zip(axes, STYLE.items()):
    tab = pd.crosstab(doc.model, doc[col], normalize="index").reindex(index=MODEL_ORDER, columns=[0, 1, 2, 3], fill_value=0) * 100
    left = np.zeros(18)
    for k in range(4):
        ax.barh(range(18), tab[k], left=left, color=COLORS4[k], edgecolor="white", linewidth=0.8, height=0.82)
        left += tab[k].values
    for b in BREAKS:
        ax.axhline(b - 0.5, color=INK, lw=0.9)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel("文章比例（%）")
handles = [Patch(facecolor=c, edgecolor="#999999", label=l) for c, l in zip(COLORS4, ["沒有此符號", "直式／緊貼", "彎式／前後空白", "兩種混用"])]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.01), fontsize=10)
axes[0].set_yticks(range(18)); axes[0].set_yticklabels(MODEL_ORDER, fontsize=9.5); axes[0].invert_yaxis()
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.8)
save(fig, "s1_unicode_glyph_choice")

# =====================================================================
# S2｜TTR 的長度效應 vs MATTR（對應 fig03）｜約 8.4 × 3.75 吋
# =====================================================================
fb = doc.mattr_fallback == 1
r_ttr = stats.spearmanr(doc.n_words, doc.ttr).statistic
r_mattr = stats.spearmanr(doc.n_words, doc.mattr50).statistic
bins = pd.qcut(doc.n_words, 10, duplicates="drop")
fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.15), sharex=True, sharey=True)
for ax, col, r, lab in [(axes[0], "ttr", r_ttr, "TTR"), (axes[1], "mattr50", r_mattr, "MATTR（視窗 50 詞）")]:
    if col == "mattr50":
        ax.scatter(doc.n_words[~fb], doc[col][~fb], s=5, color=NAVY, alpha=0.25, linewidths=0, label="≥ 50 詞：MATTR")
        ax.scatter(doc.n_words[fb], doc[col][fb], s=5, color=ACCENT, alpha=0.5, linewidths=0, label=f"< 50 詞：以 TTR 代替（{int(fb.sum())} 篇）")
    else:
        ax.scatter(doc.n_words, doc[col], s=5, color=NAVY, alpha=0.25, linewidths=0)
    med = doc.groupby(bins, observed=True).agg(x=("n_words", "median"), y=(col, "median"))
    ax.plot(med.x, med.y, color=INK, lw=2, marker="o", ms=4, label="長度分 10 組的中位數")
    ax.axvline(50, color=GRAY, lw=1, ls="--")
    ax.text(53, 0.365, "50 詞", color=GRAY, fontsize=9.5, va="bottom")
    ax.set_title(f"{lab}：Spearman ρ = {r:+.2f}", loc="left")
    ax.set_xlabel("文章長度（詞數）"); ax.grid(True, axis="y")
axes[1].legend(loc="lower right", markerscale=2.5, fontsize=9.5)
axes[0].set_ylabel("詞彙多樣性（0–1）"); axes[0].set_ylim(0.35, 1.0)
fig.tight_layout(w_pad=1.2)
save(fig, "s2_ttr_vs_mattr_length_effect")

# =====================================================================
# S3｜變異拆解（對應 fig08，精簡為 12 個特徵）｜約 7.15 × 4.25 吋
# =====================================================================
S3 = ["p_emdash", "p_emdash_tight", "p_sq_straight", "p_emdash_spaced", "p_sq_curly",
      "avg_word_len", "p_colon", "p_comma", "mattr50", "function_word_share", "sent_len_mean", "n_words"]
model_wins = pc.index[pc.eta2_model > pc.eta2_prompt].tolist()
assert sorted(model_wins) == sorted(S3[:5]), model_wins    # 這 5 個正好是全部 80 個中模型效應 > 題目效應者
show = pd.concat([pc.loc[S3[:5]].sort_values("eta2_model", ascending=False),
                  pc.loc[S3[5:]].sort_values("eta2_model", ascending=False)])
fig, ax = plt.subplots(figsize=(7.9, 4.7))
y = np.r_[np.arange(5), np.arange(5, 12) + 0.9]; left = np.zeros(len(show))
for col, colr, lab in [("eta2_model", NAVY, "模型效應"), ("eta2_prompt", LIGHT_BLUE, "題目效應"), ("eta2_residual", LIGHT_GRAY, "殘差（未解釋＋交互作用）")]:
    ax.barh(y, show[col] * 100, left=left, color=colr, edgecolor="white", linewidth=1, height=0.76, label=lab)
    left += show[col].values * 100
for yi, m, p in zip(y, show.eta2_model, show.eta2_prompt):
    ax.text(101.5, yi, f"{m*100:4.1f}%｜{p*100:4.1f}%", va="center", fontsize=9.5, color=INK, fontweight="semibold" if m > p else "normal")
ax.text(101.5, -1.0, "模型｜題目", va="center", fontsize=9.5, color=GRAY)
ax.axhline(4.95, color=ACCENT, lw=1.6)
ax.text(0, 5.02, "▲ 模型效應 > 題目效應（80 個中僅此 5 個）　▼ 題目效應 ≥ 模型效應", color=INK, fontsize=9.5, va="top", fontweight="semibold")
ax.set_yticks(y); ax.set_yticklabels([ZH[c] for c in show.index]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("佔該特徵總變異的比例（%）")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, fontsize=9.5)
fig.tight_layout()
save(fig, "s3_variance_decomposition_12features")

# =====================================================================
# S4｜模型 × 文體特徵（同題調整 z 分數，對應 fig09，12 個特徵）｜約 6.15 × 4.2 吋
# =====================================================================
S4 = ["p_emdash", "p_emdash_spaced", "p_sq_straight", "p_sq_curly", "p_dq_curly", "p_colon",
      "p_semicolon", "p_comma", "avg_word_len", "sent_len_mean", "short_sent_share", "mattr50"]
S4_LABEL = {"p_emdash": "Em dash 頻率", "p_emdash_spaced": "空白 em dash", "p_sq_straight": "直撇號 '",
            "p_sq_curly": "彎撇號 ’", "p_dq_curly": "彎雙引號 “ ”", "p_colon": "冒號", "p_semicolon": "分號",
            "p_comma": "逗號", "avg_word_len": "平均單字長度", "sent_len_mean": "平均句長",
            "short_sent_share": "短句比例", "mattr50": "MATTR"}
z = summ[summ.feature.isin(S4)].pivot(index="model", columns="feature", values="prompt_adjusted_z_mean").loc[MODEL_ORDER, S4]
assert z.notna().all().all()
fig, ax = plt.subplots(figsize=(6.8, 4.65))
sns.heatmap(z.clip(-2, 2), annot=z.round(1), fmt="", annot_kws={"size": 8.5}, cmap=DIV_CMAP, center=0, vmin=-2, vmax=2,
            linewidths=0.5, linecolor="white", cbar_kws={"label": "同題調整 z 分數", "shrink": 0.8, "pad": 0.02}, ax=ax)
for b in BREAKS:
    ax.axhline(b, color="white", lw=3)
ax.axvline(8, color=INK, lw=1, ls="--")
ax.set_xticklabels([S4_LABEL[c] for c in S4], rotation=40, ha="right")
ax.set_yticklabels(MODEL_ORDER, rotation=0, fontsize=9.5)
ax.set_xlabel("← 標點與字形　｜　詞彙與句型 →", fontsize=10); ax.set_ylabel("")
fig.tight_layout()
save(fig, "s4_model_feature_zscore_12features")

# =====================================================================
# S5｜特徵相關性（對應 fig10；兩位小數）
# =====================================================================
strong = pd.read_csv(RES / "feature_correlation_strong_pairs.csv")
S5 = ["n_words", "n_sentences", "ttr", "hapax_ratio", "mattr50",
      "p_period", "sent_len_mean", "sent_len_max", "long_sent_share", "sent_len_std", "sent_len_cv",
      "p_question", "question_sent_share", "p_emdash", "p_emdash_tight"]
assert set(strong.feature_1) | set(strong.feature_2) == set(S5)   # 正好是 15 對強相關涉及的 15 個特徵


def corr_heatmap(feats, fname, size, annot_size, label_size, cbar=True):
    sub = corr.loc[feats, feats]
    mask = np.triu(np.ones(sub.shape, dtype=bool), 0)
    fig, ax = plt.subplots(figsize=size)
    sns.heatmap(sub, mask=mask, cmap=DIV_CMAP, center=0, vmin=-1, vmax=1, annot=sub.map(lambda v: f"{v:.2f}"), fmt="",
                annot_kws={"size": annot_size}, linewidths=0.5, linecolor="white", square=True, cbar=cbar,
                cbar_kws={"label": "Spearman ρ", "shrink": 0.6, "pad": 0.01} if cbar else None, ax=ax)
    for i in range(len(feats)):
        for j in range(i):
            if abs(sub.iloc[i, j]) >= 0.7:
                ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor=INK, lw=2))
    ax.set_xticks(np.arange(len(feats)) + 0.5); ax.set_yticks(np.arange(len(feats)) + 0.5)
    ax.set_xticklabels([ZH.get(c, c) for c in feats], rotation=50, ha="right", fontsize=label_size)
    ax.set_yticklabels([ZH.get(c, c) for c in feats], rotation=0, fontsize=label_size)
    ax.set_xlim(0, len(feats) - 1); ax.set_ylim(len(feats), 1)   # 去掉全空的第一列與最後一欄
    fig.tight_layout()
    save(fig, fname)


corr_heatmap(S5, "s5_feature_correlation_15features", (6.3, 5.75), 8.5, 10, cbar=False)   # 投影片版：顏色意義寫在投影片「怎麼讀」，省下色條空間讓數字不擁擠
ORDER31 = S5 + [c for c in corr.index if c not in S5]
corr_heatmap(ORDER31, "s5b_feature_correlation_all31", (14, 12.5), 7, 10)

# =====================================================================
# S6｜Mutual Information 前 10 名（對應 fig11）｜約 7.25 × 3.9 吋
# =====================================================================
H_MODEL = float(mi.mi_model_mean.iloc[0] / mi.mi_model_normalized.iloc[0])
top = mi.head(10)
GROUP = {"glyph_style(nominal)": ("字形類別（名目）", NAVY), "punctuation": ("標點／字形頻率", MID_BLUE),
         "lexical": ("詞彙", LIGHT_BLUE), "function_word": ("功能詞", "#9AA5B1"), "sentence": ("句型", "#C9D6E8")}
fig, ax = plt.subplots(figsize=(8.0, 4.3))
y = np.arange(len(top))
ax.barh(y, top.mi_model_mean, color=[GROUP[g][1] for g in top.group], edgecolor="white", height=0.72)
ax.hlines(y, top.fold_mi_min, top.fold_mi_max, color=INK, lw=1.4)
ax.scatter(top.null_p95, y, marker="|", s=260, linewidths=2.5, color=ACCENT, zorder=3)
for yi, (v, frac) in enumerate(zip(top.mi_model_mean, top.mi_model_normalized)):
    ax.text(max(v, top.fold_mi_max.iloc[yi]) + 0.005, yi, f"{v:.3f}（{frac*100:.1f}%）", va="center", fontsize=9.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([ZH[c] for c in top.index]); ax.invert_yaxis()
ax.set_xlim(0, 0.40); ax.set_xlabel(f"MI（nats）；括號：佔模型標籤熵 H = {H_MODEL:.2f} nats 的比例")
handles = [Patch(color=GROUP[g][1], label=GROUP[g][0]) for g in dict.fromkeys(top.group)]
handles += [plt.Line2D([], [], color=INK, lw=1.4, label="各訓練折 MI 範圍（5 折）"),
            plt.Line2D([], [], color=ACCENT, marker="|", ls="", ms=12, mew=2.5, label="隨機打亂標籤 95 百分位")]
ax.legend(handles=handles, loc="lower right", fontsize=9)
fig.tight_layout()
save(fig, "s6_mutual_information_top10")

# ---- 給 slide_content.md 用的核對數字 ----
punct = ["p_comma", "p_period", "p_colon", "p_semicolon", "p_question", "p_dq_straight", "p_dq_curly",
         "p_sq_straight", "p_sq_curly", "p_hyphen", "p_emdash", "p_emdash_spaced", "p_emdash_tight"]
pp = corr.loc[punct, punct].where(np.triu(np.ones((13, 13), dtype=bool), 1)).stack().dropna().abs()
print(f"S2 ρ: TTR {r_ttr:+.3f}, MATTR {r_mattr:+.3f}; fallback {int(fb.sum())}")
print(f"S5 標點特徵 {len(pp)} 對中 |ρ| < 0.35：{int((pp < 0.35).sum())}")
print("S6 H(model) =", round(H_MODEL, 3))
