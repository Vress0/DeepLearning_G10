"""產生 C 部分「易讀版」簡報：presentation/C_stylometric_analysis_easy.pptx

定位：大學深度學習期末專題進度報告（與組員 B 的 EDA 簡報難度相近）。
- 與正式完整版（make_slides.py → C_stylometric_analysis.pptx）內容、數據相同，只改呈現方式；不覆蓋完整版。
- 每頁固定閱讀順序：分析什麼 → 我們發現（資料直接計算）→ 對後續模型的幫助（推論）→ 限制。
- 正文 18 pt；較複雜的統計方法、敏感度分析、特徵數量差異等細節移到備忘稿。
- 圖表沿用 figures_slides/（只讀 results/*.csv 產生），只指定寬度、不拉伸。
- 建置前以 results/*.csv 核對頁面上的數字，不一致就停止。
- 執行：.venv/bin/python make_slides_easy.py [--export]
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

C_DIR = Path(__file__).resolve().parent
assert C_DIR.name == "C_stylometric_analysis"
FIG, RES, OUT = C_DIR / "figures_slides", C_DIR / "results", C_DIR / "presentation"
OUT.mkdir(exist_ok=True)

# =====================================================================
# 0. 數字核對（頁面上的數字，含四捨五入後的寫法）
# =====================================================================
doc = pd.read_csv(RES / "document_features.csv")
pc = pd.read_csv(RES / "feature_prompt_controlled_tests.csv", index_col=0)
mi = pd.read_csv(RES / "feature_importance_mi.csv", index_col=0)
sim = pd.read_csv(RES / "model_profile_similarity.csv")
corr = pd.read_csv(RES / "feature_correlation.csv", index_col=0)
strong = pd.read_csv(RES / "feature_correlation_strong_pairs.csv")


def doc_share(cond, prefix):
    m = doc.model.str.startswith(prefix)
    return (cond[m].groupby(doc.model[m]).mean() * 100)


sp = lambda a, b: abs(doc[[a, b]].corr("spearman").iloc[0, 1])
CHECKS = {
    "C-1 Gemini 無 em dash ≥ 99%": (doc_share(doc.p_emdash == 0, "gemini").min() >= 99, True),
    "C-1 Claude/GLM 彎撇號 0 篇": (int(doc[doc.model.str.startswith(("claude", "glm"))].p_sq_curly.gt(0).sum()), 0),
    "C-1 GPT 彎撇號 42–53%": (f"{doc_share(doc.p_sq_curly > 0, 'gpt').min():.0f}–{doc_share(doc.p_sq_curly > 0, 'gpt').max():.0f}", "42–53"),
    "C-2 ρ TTR / MATTR": ((round(doc[["n_words", "ttr"]].corr("spearman").iloc[0, 1], 2), round(doc[["n_words", "mattr50"]].corr("spearman").iloc[0, 1], 2)), (-0.83, -0.36)),
    "C-2 不足 50 詞 291 篇": (int(doc.mattr_fallback.sum()), 291),
    "C-3 5 / 80": ((int((pc.eta2_model > pc.eta2_prompt).sum()), int(pc.friedman_p.notna().sum())), (5, 80)),
    "C-3 平均句長 題目 54% / 模型 3%": ((round(pc.loc["sent_len_mean", "eta2_prompt"] * 100), round(pc.loc["sent_len_mean", "eta2_model"] * 100)), (54, 3)),
    "C-3 149 組 × 18": (int(doc.groupby("prompt_id").size().eq(18).sum()), 149),
    "C-4 同 / 跨公司 0.55 / −0.18": ((round(sim[sim.same_provider].profile_r.mean(), 2), round(sim[~sim.same_provider].profile_r.mean(), 2)), (0.55, -0.18)),
    "C-4 最高 fable-5 vs glm-5.3 0.95": ((sim.iloc[0].model_1, sim.iloc[0].model_2, round(sim.profile_r.max(), 2)), ("claude-fable-5", "glm-5.3", 0.95)),
    "C-4 31 個特徵": (len(corr), 31),
    "C-4 斜體 15 篇": (int((doc.md_italic > 0).sum()), 15),
    "C-5 15 對 |ρ| ≥ 0.7": (len(strong), 15),
    "C-5 0.99 / 0.98": ((round(sp("p_question", "question_sent_share"), 2), round(sp("ttr", "hapax_ratio"), 2)), (0.99, 0.98)),
    "C-6 79 個特徵": (len(mi), 79),
    "C-6 前 6 名皆標點／字形": (bool(mi.head(6).group.isin(["punctuation", "glyph_style(nominal)"]).all()), True),
    "C-6 最高 11%": (round(mi.mi_model_normalized.iloc[0] * 100), 11),
}
bad = {k: v for k, v in CHECKS.items() if v[0] != v[1]}
assert not bad, f"頁面數字與 results 不一致：{bad}"
print(f"數字核對：{len(CHECKS)} 項全部一致")

# =====================================================================
# 1. 樣式與共用元件
# =====================================================================
NAVY, MID, BODY, GRAY = "1F3A5F", "3E6FA8", "333333", "6B6B6B"
TINT = "EEF3F9"
LATIN, EA = "Arial", "Microsoft JhengHei"
W, H, LM, RM = 13.333, 7.5, 0.5, 0.5
TOP = 1.95                       # 內容區上緣
BOTTOM = 6.33                    # 內容區下緣（之下為限制與頁尾）
BODY_PT, NUM_PT = 18, 30

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
sx = W / 10
for shp in list(prs.slide_master.shapes) + [s for lay in prs.slide_layouts for s in lay.placeholders]:
    shp.left, shp.width = int(shp.left * sx), int(shp.width * sx)
theme_part = prs.slide_master.part.part_related_by(RT.THEME)
xml = theme_part.blob.decode("utf-8")
xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', r"\g<1>Arial", xml)
xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface="Arial"[^>]*/>\s*<a:ea typeface=")[^"]*', r"\g<1>" + EA, xml)
xml = re.sub(r'(<a:font script="Hant" typeface=")[^"]*', r"\g<1>" + EA, xml)
theme_part._blob = xml.encode("utf-8")


def style_run(run, size, color=BODY, bold=False):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, LATIN
    f.color.rgb = RGBColor.from_string(color)
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "zh-TW"); rPr.set("altLang", "en-US")
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea")); rPr.find(qn("a:latin")).addnext(ea)
    ea.set("typeface", EA)


def fill(tf, paras, size, color, margin=0.04, anchor=MSO_ANCHOR.TOP):
    tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = para.get("spacing", 1.05)
        p.space_after = Pt(para.get("after", 4)); p.alignment = para.get("align", PP_ALIGN.LEFT)
        runs = para["runs"] if not isinstance(para["runs"], str) else [(para["runs"], {})]
        for text, o in runs:
            for k, piece in enumerate(text.split("\n")):
                if k:
                    p.add_line_break()
                r = p.add_run(); r.text = piece
                style_run(r, o.get("size", para.get("size", size)), o.get("color", color), o.get("bold", False))


def textbox(slide, x, y, w, h, paras, size=BODY_PT, color=BODY, name=None, margin=0.04, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill(tb.text_frame, paras, size, color, margin, anchor)
    return tb


def picture(slide, name, x, y, max_w, max_h, alt):
    pw, ph = Image.open(FIG / f"{name}.png").size
    w = min(max_w, max_h * pw / ph)
    pic = slide.shapes.add_picture(str(FIG / f"{name}.png"), Inches(x), Inches(y), width=Inches(w))
    assert abs(pic.width / pic.height - pw / ph) < 0.01, "圖片長寬比被改變"
    pic.name = name; pic._element.nvPicPr.cNvPr.set("descr", alt)
    return w, w * ph / pw


def findings(slide, x, w, rows, row_h=0.9, top=TOP, num_w=1.45):
    """「我們發現」：左欄大數字、右欄一句話說明。"""
    textbox(slide, x, top, w, 0.45, [{"runs": [("我們發現", {"bold": True, "color": NAVY, "size": 20})], "after": 0}], name="Findings header")
    hs = row_h if isinstance(row_h, (list, tuple)) else [row_h] * len(rows)
    for i, (num, text) in enumerate(rows):
        y, rh = top + 0.52 + sum(hs[:i]), hs[i]
        textbox(slide, x, y, num_w, rh - 0.08, [{"runs": [(num, {"bold": True, "color": NAVY})], "after": 0, "spacing": 1.0}],
                size=NUM_PT, name=f"Finding {i+1} number", anchor=MSO_ANCHOR.TOP)
        textbox(slide, x + num_w + 0.05, y + 0.02, w - num_w - 0.05, rh - 0.08, [{"runs": text, "after": 0}], name=f"Finding {i+1} text")


def help_box(slide, x, y, w, h, text):
    """「對後續模型的幫助」：推論，用淺色底塊與發現區分。"""
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor.from_string(TINT)
    shp.line.fill.background(); shp.shadow.inherit = False; shp.name = "Implication"
    fill(shp.text_frame, [{"runs": [("對後續模型的幫助", {"bold": True, "color": NAVY}), ("（推論）", {"color": GRAY, "size": 15})], "after": 4},
                          {"runs": text, "after": 0}], BODY_PT, BODY, margin=0.14)


def new_slide(code, title, analysis, limit, sources, notes, analysis_box=(LM, 1.12, W - LM - RM, 0.72)):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(LM), Inches(0.35), Inches(W - LM - RM), Inches(0.75)
    tf = t.text_frame; tf.clear(); tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.margin_left = tf.margin_right = Inches(0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    for text, color in [(f"{code}｜", MID), (title, NAVY)]:
        r = p.add_run(); r.text = text; style_run(r, 30, color, True)
    textbox(s, *analysis_box, [{"runs": [("分析什麼：", {"bold": True, "color": NAVY}), (analysis, {})], "after": 0}],
            size=BODY_PT, color=BODY, name="Analysis", margin=0)
    textbox(s, LM, 6.4, W - LM - RM, 0.36, [{"runs": [("限制：", {"bold": True}), (limit, {})], "after": 0}],
            size=14, color=GRAY, name="Limitation", margin=0)
    textbox(s, LM, 6.86, 9.3, 0.4, [{"runs": [("來源：", {"bold": True}), (sources, {})], "after": 0, "spacing": 1.0}],
            size=11, color=GRAY, name="Footer sources", margin=0)
    textbox(s, W - RM - 3.0, 7.03, 3.0, 0.24, [{"runs": "C 特徵工程與文體分析｜沈品沅", "align": PP_ALIGN.RIGHT, "after": 0}],
            size=11, color=GRAY, name="Footer author", margin=0)
    s.notes_slide.notes_text_frame.text = notes + "\n\n完整數字與方法細節見完整版簡報 C_stylometric_analysis.pptx 與 research_findings.md。"
    return s


def caption(slide, x, y, w, text, h=0.3):
    textbox(slide, x, y, w, h, [{"runs": text, "after": 0, "spacing": 1.0}], size=13, color=GRAY, name="Figure caption", margin=0)


RX = 8.35                         # 右側文字欄起點（多數頁面）

# =====================================================================
# C-1
# =====================================================================
s = new_slide("C-1", "不同 AI 有不同的標點使用習慣",
              "同一種標點，各模型選用哪一種字元？例如直撇號 ' 與彎撇號 ’，以及破折號 em dash「—」",
              "資料經 Kaggle 輕微格式清理；沒用到這些符號的文章仍帶有線索，但無法區分同一家公司的不同版本",
              "train.csv 本機計算（analysis.ipynb §6）｜交叉比對 alvinnnnnnnnnn/Name-That-LLM（GitHub）｜Freeburg (2026), arXiv:2603.27006",
              "細節：Gemini 4 個模型 99.3–100% 文章沒有 em dash；Claude 5 個與 GLM 2 個模型 0 篇使用彎撇號 ’（只用直撇號，57.3–72.7% 文章）；"
              "GPT 5 個模型 42.0–52.7% 文章使用彎撇號。前後空白的 em dash「x — y」只出現在 claude-opus-4-6（26.7%）、claude-opus-5（25.3%）與 GLM 兩版（2–3%）。\n"
              "沒出現也是線索：1,647 篇沒有 em dash 的文章中 Google 佔 36.4%（全資料 22.2%）。\n"
              "推論：字形差異可能來自各家訓練資料或輸出後處理，本資料無法驗證成因。\n"
              "來源網址：https://github.com/alvinnnnnnnnnn/Name-That-LLM ；https://arxiv.org/abs/2603.27006")
fw, fh = picture(s, "s1_unicode_glyph_choice", LM, TOP, 7.55, 4.05, "堆疊長條圖：18 個模型的撇號、雙引號、em dash 字元使用比例")
caption(s, LM, TOP + fh + 0.03, fw, "每列是一個模型（約 150 篇）；灰色＝文章沒有用到這個符號")
findings(s, RX, W - RM - RX, [
    ("≥ 99%", "Gemini 的文章\n不用 em dash「—」"),
    ("0 篇", "Claude 與 GLM\n在本訓練集中\n未出現彎撇號 ’"),
    ("42–53%", "GPT 的文章\n使用彎撇號 ’"),
], num_w=1.85, row_h=[0.8, 1.05, 0.8])
help_box(s, RX, 5.15, W - RM - RX, 1.18, "保留原始字元、不要把標點統一，\n模型才學得到這些差異")

# =====================================================================
# C-2
# =====================================================================
s = new_slide("C-2", "文章長度會影響詞彙多樣性的判斷",
              "比較各模型的用字豐富度，並檢查它是否受文章長短影響；圖中黑線越平＝越不受影響",
              "MATTR 仍與長度有中度相關；291 篇不足 50 詞，只能用 TTR 代替（圖中橘點）",
              "train.csv 本機計算（analysis.ipynb §7）｜Covington & McFall (2010), MATTR, J. Quant. Linguistics 17(2)（部分查證）",
              "細節：Spearman ρ（詞數, TTR）= −0.83；ρ（詞數, MATTR）= −0.36。「只出現一次的詞比例」ρ = −0.79。\n"
              "291 篇（10.8%）不足 50 詞，無法套用 50 詞視窗，以 TTR 代替並另外標記。\n"
              "敏感度分析：視窗改為 25 詞時，各模型 MATTR 平均的排序 ρ = 0.971。視窗 50 詞為本研究自訂，非原文建議值。\n"
              "同題比較中 MATTR 只有 6.6% 變異來自模型、39.2% 來自題目。\n"
              "DOI：https://doi.org/10.1080/09296171003643098（原文未讀，書目經 koRpus 文件確認）")
fw, fh = picture(s, "s2_ttr_vs_mattr_length_effect", LM, TOP, 8.6, 3.6, "散佈圖：文章長度與 TTR、MATTR 的關係（每點一篇文章）")
textbox(s, LM, TOP + fh + 0.08, fw, 0.72, [{"runs": [("TTR", {"bold": True, "color": NAVY}), ("＝不重複的詞 ÷ 總詞數", {})], "after": 2},
                                           {"runs": [("MATTR", {"bold": True, "color": NAVY}), ("＝以 50 詞視窗逐詞滑動，計算每個視窗的 TTR 再平均", {})], "after": 0}],
        name="Terms", margin=0)
RX2 = LM + fw + 0.35
findings(s, RX2, W - RM - RX2, [
    ("−0.83", "TTR：文章越長\n數值越低"),
    ("−0.36", "MATTR：長度的\n影響明顯變小"),
], row_h=1.05, num_w=1.25)
help_box(s, RX2, 4.75, W - RM - RX2, 1.58, "改用 MATTR，\n降低文章長度對\n模型比較的干擾")

# =====================================================================
# C-3
# =====================================================================
s = new_slide("C-3", "文字風格的差異，來自模型還是題目？",
              "149 道題目都由 18 個模型各回答一次，可以把每個特徵的差異拆成「模型造成」與「題目造成」",
              "灰色「殘差」包含無法分開的「模型 × 題目」交互作用；這些比例是描述性數字，不是準確率",
              "train.csv 本機計算（analysis.ipynb §10）｜SciPy friedmanchisquare、false_discovery_control（Benjamini & Hochberg, 1995）",
              "方法：149 組完整 Prompt × 18 模型 = 2,682 篇的平衡區組設計（p002 缺 claude-fable-5 一篇，已排除）。"
              "η² 拆解：總變異 = 模型 + 題目 + 殘差；每格只有 1 篇，交互作用無法與隨機誤差分開，兩者都在殘差中。\n"
              "細節：80 個受檢特徵中只有 5 個 η²(model) > η²(prompt)：em dash 頻率 36.8% vs 7.3%（Kendall's W = 0.465）、緊貼 em dash、直撇號、空白 em dash、彎撇號。"
              "平均句長：模型 3.1%、題目 54.2%；平均單字長度：模型 17.4%、題目 54.8%；文章長度：模型 1.0%（與 B 一致）。\n"
              "Friedman 檢定 80 個中 67 個 q < 0.05，但區組多時小效果也容易顯著，應以 η² 判斷。圖中只顯示 12 個代表特徵，完整見 figures/fig08。")
fw, fh = picture(s, "s3_variance_decomposition_12features", LM, TOP, 7.55, 4.38, "堆疊長條圖：12 個文體特徵的變異拆成模型、題目與殘差")
findings(s, RX, W - RM - RX, [
    ("5 / 80", "只有 5 個特徵\n模型影響大於題目影響，\n全和 em dash 或撇號有關"),
    ("54%", "平均句長的差異\n有 54% 來自題目，\n模型只占 3%"),
], row_h=1.15)
help_box(s, RX, 4.75, W - RM - RX, 1.58, "訓練與驗證要「依題目分組」切資料，模型才不會只是記住題目")

# =====================================================================
# C-4
# =====================================================================
s = new_slide("C-4", "同一家公司的 AI 寫作風格通常較相似",
              "先扣除題目的影響，再把每個模型的 31 個風格特徵當成「風格輪廓」，\n計算模型之間的相似度 r（−1～1，越大越像）",
              "相似度不等於分類準確率；Anthropic 各版本差異較大。補充：資料中幾乎沒有 Markdown 格式與換行",
              "train.csv 本機計算（analysis.ipynb §9、§10.1）｜交叉比對 Ryqn0/name-that-llm PR #3；jerrythomas/name-that-llm（GitHub）",
              "方法：每篇先減去同一題 18 個模型的平均再標準化（同題調整 z 分數），取模型平均；31 維向量兩兩計算相關，共 153 對。圖中只顯示 12 個特徵。\n"
              "細節：同公司平均 r = 0.547、不同公司 −0.184。Google 內部 0.632（0.30–0.94）、OpenAI 0.589（0.16–0.81）、Anthropic 0.414（−0.07–0.67，opus-5 與 sonnet-5 最低）。"
              "claude-fable-5 與 glm-5.3 r = 0.950 為最高；Claude–GLM 平均 0.564。claude-opus-5 短句比例 z = +1.0。\n"
              "Markdown（Fig 07）：2,699 篇中粗體、標題、條列、程式碼、空白行、換行皆為 0；僅 15 篇斜體、5 篇 LaTeX。\n"
              "待驗證（H2）：混淆集中在 Claude 與 GLM、Gemini 3.7 與 3.8、GPT-5.6 三個版本之間。\n"
              "來源網址：https://github.com/Ryqn0/name-that-llm/pull/3 ；https://github.com/jerrythomas/name-that-llm")
fw, fh = picture(s, "s4_model_feature_zscore_12features", LM, TOP, 7.2, 4.05, "熱力圖：18 個模型在 12 個風格特徵上的相對偏好")
caption(s, LM, TOP + fh + 0.04, fw, "紅＝比同題其他模型多用，藍＝少用")
RX4 = LM + fw + 0.45
findings(s, RX4, W - RM - RX4, [
    ("0.55", "同一家公司模型的平均相似度"),
    ("−0.18", "不同公司模型的平均相似度"),
    ("0.95", "例外：claude-fable-5\n與 glm-5.3 最相似"),
])
help_box(s, RX4, 5.05, W - RM - RX4, 1.28, "Claude 與 GLM、Gemini 各版本\n文體較相似，可優先驗證是否容易混淆")

# =====================================================================
# C-5
# =====================================================================
s = new_slide("C-5", "部分文字特徵提供相似的資訊",
              "計算特徵兩兩之間的相關 ρ（−1～1），越接近 ±1 代表越相似；圖中粗框＝高度相關",
              "低相關不代表一定互補；這是特徵之間的相關，不是與模型的關聯，也不是準確率",
              "train.csv 本機計算（analysis.ipynb §11）｜SciPy spearmanr 官方文件",
              "細節：31 個主要數值特徵、465 對中 15 對 |ρ| ≥ 0.70。定義重疊：問號頻率–問句比例 0.99、TTR–只出現一次的詞比例 0.98、句點頻率–平均句長 −0.97、"
              "em dash 頻率–緊貼 em dash 0.95、句長標準差–變異係數 0.90；長度造成：句子數–詞數 0.90、TTR–詞數 −0.83 等。\n"
              "13 個標點特徵的 78 對中 77 對 |ρ| < 0.35。圖為 15 對強相關涉及的 15 個特徵；完整 31×31 見 figures_slides/s5b_feature_correlation_all31。\n"
              "顯示 0.70 但無粗框者（平均句長–長句比例 0.698）四捨五入前未達門檻。",
              analysis_box=(7.25, 1.2, W - RM - 7.25, 1.0))
fw, fh = picture(s, "s5_feature_correlation_15features", LM, 1.2, 6.3, 5.1, "下三角熱力圖：15 個文字特徵之間的 Spearman 相關係數")
RX5 = LM + fw + 0.45
findings(s, RX5, W - RM - RX5, [
    ("15 對", "31 個特徵中，有 15 對高度相關（|ρ| ≥ 0.7）"),
    ("0.99", "「問號頻率」與「問句比例」高度相關"),
], top=2.3)
help_box(s, RX5, 4.75, W - RM - RX5, 1.58, "高相關特徵可能重複，可用特徵選擇或\n消融實驗決定是否都要保留")

# =====================================================================
# C-6
# =====================================================================
s = new_slide("C-6", "哪些文字特徵最值得用來辨識 AI？",
              "用 Mutual Information（MI）替 79 個特徵排名。\nMI＝知道某個特徵後，「是哪個模型寫的」的不確定性減少多少",
              "MI 不等於準確率；在訓練資料內排名穩定，不代表測試集也一樣",
              "train.csv 本機計算（analysis.ipynb §12）｜scikit-learn mutual_info_classif、StratifiedGroupKFold｜Kraskov et al. (2004)；Ross (2014)",
              "細節：前 6 名 em dash 空白樣式 0.319 nats（11.0%）、em dash 頻率 0.286、撇號字形 0.274、緊貼 em dash 0.249、直撇號 0.178、彎撇號 0.155。"
              "79 個特徵中 41 個高於隨機基準（打亂標籤 20 次的 95 百分位）。最高特徵減少 17.2% 的提供者標籤熵。\n"
              "依 prompt_id 分組 5 折、只用訓練折計算時，排名與全資料 ρ = 0.83–0.89，前 15 名重疊 12–14 個（不等於測試集泛化）。\n"
              "特徵數量：C-3 的 η² 用 80 個、MI 用 79 個，共用 74 個；η² 另含 6 個稀少特徵，MI 另含 3 個字形類別、1 個不足 50 詞旗標與全為 0 的 fw_indeed"
              "（其 MI 0.001 為 sklearn 加入微小雜訊造成的估計雜訊，低於隨機基準）。\n"
              "交給 D 的待驗證假設：H1 保留原始 Unicode 的 char n-gram 優於標點正規化版本；H2 混淆集中在 Claude 與 GLM 等；"
              "H3 手工文體特徵與 n-gram／encoder 融合後，可能產生互補效果並提升 Balanced Accuracy。特徵篩選與 scaler 須在訓練折內 fit。\n"
              "DOI：https://doi.org/10.1103/PhysRevE.69.066138 ；https://doi.org/10.1371/journal.pone.0087357")
fw, fh = picture(s, "s6_mutual_information_top10", LM, TOP, 7.6, 4.0, "橫條圖：Mutual information 前 10 名特徵與隨機基準")
caption(s, LM, TOP + fh + 0.03, fw, "長條越長＝關聯越強；橘色刻度＝隨機基準，高於隨機基準的特徵值得優先研究")
findings(s, RX, W - RM - RX, [
    ("前 6 名", "全是 em dash 與撇號\n等標點字元特徵"),
    ("11%", "單一特徵最多只減少\n11% 不確定性，\n需組合使用"),
], row_h=1.05)
help_box(s, RX, 4.65, W - RM - RX, 1.68, "交給 D 驗證：保留原始字元的\nn-gram，並與手工特徵融合，\n能否提升 Balanced Accuracy")

out = OUT / "C_stylometric_analysis_easy.pptx"
prs.core_properties.title = "Name That LLM｜C 特徵工程與文體分析（易讀版）"
prs.core_properties.author = "沈品沅"
prs.save(out)
print("saved", out.relative_to(C_DIR), f"{out.stat().st_size / 1e6:.1f} MB")

# =====================================================================
# --export：以 Microsoft PowerPoint 匯出 PDF 與逐頁預覽（不會關閉使用者已開啟的檔案）
# =====================================================================
if "--export" in sys.argv:
    from slide_export import export_pdf_and_previews
    fonts = export_pdf_and_previews(out, OUT / "preview_easy")
    assert set(fonts) <= {"Arial-BoldMT", "ArialMT", "MicrosoftJhengHeiBold", "MicrosoftJhengHeiRegular"}, f"出現替代字型：{fonts}"
