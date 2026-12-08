"""產生 Week 12 C 部分正式簡報：presentation/C_stylometric_analysis.pptx

- 版面 16:9（13.333 × 7.5 吋），6 頁正文，無封面（之後與 A、B、D 合併）。
- 圖表直接使用 figures_slides/ 的 300 DPI PNG，只指定寬度、保留原始長寬比（不拉伸）。
- 所有文字都是可編輯的文字方塊；中文字型 Microsoft JhengHei，英數字 Arial。
- 建置前會用 results/*.csv 重新核對投影片上的關鍵數字，不一致就停止（不寫出檔案）。
- 執行：.venv/bin/python make_slides.py（在 C_stylometric_analysis/ 內）
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

C_DIR = Path(__file__).resolve().parent
assert C_DIR.name == "C_stylometric_analysis"
FIG, RES, OUT = C_DIR / "figures_slides", C_DIR / "results", C_DIR / "presentation"
OUT.mkdir(exist_ok=True)

# =====================================================================
# 0. 數字核對：投影片上的數字必須與 results/*.csv 一致
# =====================================================================
doc = pd.read_csv(RES / "document_features.csv")
pc = pd.read_csv(RES / "feature_prompt_controlled_tests.csv", index_col=0)
mi = pd.read_csv(RES / "feature_importance_mi.csv", index_col=0)
sim = pd.read_csv(RES / "model_profile_similarity.csv")
corr = pd.read_csv(RES / "feature_correlation.csv", index_col=0)
strong = pd.read_csv(RES / "feature_correlation_strong_pairs.csv")
summ = pd.read_csv(RES / "model_feature_summary.csv")


def share(mask_col, cond, models):
    return (doc[cond].groupby(doc.model).size().reindex(models, fill_value=0) / doc.groupby("model").size()[models] * 100)


GEM = [m for m in doc.model.unique() if m.startswith("gemini")]
CG = [m for m in doc.model.unique() if m.startswith(("claude", "glm"))]
GPT = [m for m in doc.model.unique() if m.startswith("gpt")]
no_em = doc.p_emdash == 0
z = summ.set_index(["model", "feature"]).prompt_adjusted_z_mean
anth = sim[sim.model_1.str.startswith("claude") & sim.model_2.str.startswith("claude")]
punct13 = ["p_comma", "p_period", "p_colon", "p_semicolon", "p_question", "p_dq_straight", "p_dq_curly",
           "p_sq_straight", "p_sq_curly", "p_hyphen", "p_emdash", "p_emdash_spaced", "p_emdash_tight"]
pp = corr.loc[punct13, punct13].where(np.triu(np.ones((13, 13), dtype=bool), 1)).stack().dropna().abs()
H_model = mi.mi_model_mean.iloc[0] / mi.mi_model_normalized.iloc[0]

CHECKS = {
    "Gemini 無 em dash 99.3–100%": (f"{share(0, no_em, GEM).min():.1f}–{share(0, no_em, GEM).max():.0f}", "99.3–100"),
    "Claude+GLM 彎撇號 0 篇": (int((doc[doc.model.isin(CG)].p_sq_curly > 0).sum()), 0),
    "GPT 彎撇號 42.0–52.7%": (f"{share(0, doc.p_sq_curly > 0, GPT).min():.1f}–{share(0, doc.p_sq_curly > 0, GPT).max():.1f}", "42.0–52.7"),
    "空白 em dash 4 個模型": (int((doc[doc.p_emdash_spaced > 0].model.nunique())), 4),
    "opus-4-6 / opus-5 空白 em dash": (tuple(share(0, doc.p_emdash_spaced > 0, ["claude-opus-4-6", "claude-opus-5"]).round(1)), (26.7, 25.3)),
    "無 em dash 1,647 篇": (int(no_em.sum()), 1647),
    "其中 Google 36.4% / 全資料 22.2%": ((round((doc[no_em].provider == "Google").mean() * 100, 1), round((doc.provider == "Google").mean() * 100, 1)), (36.4, 22.2)),
    "ρ TTR / MATTR": ((round(doc[["n_words", "ttr"]].corr("spearman").iloc[0, 1], 2), round(doc[["n_words", "mattr50"]].corr("spearman").iloc[0, 1], 2)), (-0.83, -0.36)),
    "不足 50 詞 291 篇（10.8%）": ((int(doc.mattr_fallback.sum()), round(doc.mattr_fallback.mean() * 100, 1)), (291, 10.8)),
    "MATTR η² 模型 6.6% / 題目 39.2%": ((round(pc.loc["mattr50", "eta2_model"] * 100, 1), round(pc.loc["mattr50", "eta2_prompt"] * 100, 1)), (6.6, 39.2)),
    "80 個受檢特徵": (int(pc.friedman_p.notna().sum()), 80),
    "5 個模型效應 > 題目效應": (int((pc.eta2_model > pc.eta2_prompt).sum()), 5),
    "平衡設計 149 × 18 = 2,682": (int(doc.groupby("prompt_id").size().eq(18).sum()) * 18, 2682),
    "平均句長 3.1% / 54.2%": ((round(pc.loc["sent_len_mean", "eta2_model"] * 100, 1), round(pc.loc["sent_len_mean", "eta2_prompt"] * 100, 1)), (3.1, 54.2)),
    "文章長度模型 1.0%": (round(pc.loc["n_words", "eta2_model"] * 100, 1), 1.0),
    "em dash 36.8% / 7.3%": ((round(pc.loc["p_emdash", "eta2_model"] * 100, 1), round(pc.loc["p_emdash", "eta2_prompt"] * 100, 1)), (36.8, 7.3)),
    "同 / 跨提供者 r": ((round(sim[sim.same_provider].profile_r.mean(), 3), round(sim[~sim.same_provider].profile_r.mean(), 3)), (0.547, -0.184)),
    "Anthropic 內部 r 範圍": ((round(anth.profile_r.min(), 2), round(anth.profile_r.max(), 2)), (-0.07, 0.67)),
    "fable-5 vs glm-5.3 r（最高）": ((sim.iloc[0].model_1, sim.iloc[0].model_2, sim.profile_r.max()), ("claude-fable-5", "glm-5.3", 0.95)),
    "153 組模型對": (len(sim), 153),
    "opus-5 短句 z +1.0": (round(z[("claude-opus-5", "short_sent_share")], 1), 1.0),
    "斜體 15 篇 / LaTeX 5 篇": ((int((doc.md_italic > 0).sum()), int((doc.latex_inline > 0).sum())), (15, 5)),
    "Markdown／換行 0 篇": (int((doc[["md_bold", "md_heading", "md_ul", "md_ol", "md_code_fence", "md_inline_code", "blank_lines", "newline_per_100w"]] > 0).any(axis=1).sum()), 0),
    "465 對 / 15 對強相關": ((len(corr) * (len(corr) - 1) // 2, len(strong)), (465, 15)),
    "標點 78 對中 77 對 < 0.35": ((len(pp), int((pp < 0.35).sum())), (78, 77)),
    # 以逐篇特徵重算完整精度（feature_correlation.csv 只存 4 位小數，−0.97495 會被存成 −0.9750，再四捨五入會變 0.98）
    "代表相關係數": (tuple(float(f"{abs(doc[[a, b]].corr('spearman').iloc[0, 1]):.2f}") for a, b in [("p_question", "question_sent_share"), ("ttr", "hapax_ratio"), ("p_period", "sent_len_mean"), ("p_emdash", "p_emdash_tight"), ("n_sentences", "n_words"), ("ttr", "n_words")]),
                    (0.99, 0.98, 0.97, 0.95, 0.9, 0.83)),
    "MI 前 6 名皆字形或標點": (bool(mi.head(6).group.isin(["punctuation", "glyph_style(nominal)"]).all()), True),
    "MI 79 個 / 41 個高於基準": ((len(mi), int(mi.above_null.sum())), (79, 41)),
    "最高特徵 11.0% / 提供者 17.2%": ((round(mi.mi_model_normalized.iloc[0] * 100, 1), round(mi.mi_provider_normalized.iloc[0] * 100, 1)), (11.0, 17.2)),
    "H(model) 2.89": (round(H_model, 2), 2.89),
    "fw_indeed 全為 0 且未超過基準": ((bool((doc.fw_indeed == 0).all()), bool(mi.loc["fw_indeed", "above_null"])), (True, False)),
}
bad = {k: v for k, v in CHECKS.items() if v[0] != v[1]}
assert not bad, f"投影片數字與 results 不一致：{bad}"
print(f"數字核對：{len(CHECKS)} 項全部一致")

# =====================================================================
# 1. 樣式
# =====================================================================
NAVY, MID, BODY, GRAY = "1F3A5F", "3E6FA8", "333333", "6B6B6B"
AMBER, TINT, TINT_GRAY = "8A5A00", "EEF3F9", "F4F4F4"
LIGHT_BLUE, LIGHT_GRAY = "A9C4E6", "D9D9D9"
LATIN, EA = "Arial", "Microsoft JhengHei"
TAG = {"觀察": NAVY, "推論": MID, "待驗證": AMBER, "限制": GRAY}
W, H = 13.333, 7.5
LM, RM = 0.5, 0.5                         # 左右邊距
CONTENT_TOP = 1.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)

# 預設範本是 4:3：把母片與版面配置的佔位符水平拉到 16:9，避免合併後新增投影片時錯位
sx = W / 10
for shp in list(prs.slide_master.shapes) + [s for lay in prs.slide_layouts for s in lay.placeholders]:
    shp.left, shp.width = int(shp.left * sx), int(shp.width * sx)

# 佈景主題字型：英數 Arial、東亞（含繁中 Hant）Microsoft JhengHei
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
    latin = rPr.find(qn("a:latin"))
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea")); latin.addnext(ea)
    ea.set("typeface", EA)


def add_runs(p, runs, size, color=BODY):
    """runs: str 或 [(文字, {"bold":…, "color":…, "size":…}), …]"""
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, o in runs:
        r = p.add_run(); r.text = text
        style_run(r, o.get("size", size), o.get("color", color), o.get("bold", False))


def set_bullet(p, indent_in=0.2, color=NAVY):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent_in))); pPr.set("indent", str(-Inches(indent_in)))
    clr = etree.SubElement(pPr, qn("a:buClr")); s = etree.SubElement(clr, qn("a:srgbClr")); s.set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def textbox(slide, x, y, w, h, paras, size=14, color=BODY, name=None, margin=0.04, anchor=MSO_ANCHOR.TOP):
    """paras: [{"runs":…, "bullet":bool, "after":pt, "before":pt, "align":…, "size":…}]"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill_frame(tb.text_frame, paras, size, color, margin, anchor)
    return tb


def fill_frame(tf, paras, size, color, margin, anchor):
    tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin); tf.margin_top = tf.margin_bottom = Inches(margin)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = para.get("spacing", 1.08)
        p.space_after = Pt(para.get("after", 4)); p.space_before = Pt(para.get("before", 0))
        p.alignment = para.get("align", PP_ALIGN.LEFT)
        if para.get("bullet"):
            set_bullet(p)
        add_runs(p, para["runs"], para.get("size", size), para.get("color", color))


def box(slide, x, y, w, h, paras, fill=TINT, size=14, name=None, margin=0.12):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor.from_string(fill)
    shp.line.fill.background(); shp.shadow.inherit = False
    if name:
        shp.name = name
    fill_frame(shp.text_frame, paras, size, BODY, margin, MSO_ANCHOR.TOP)
    return shp


def swatch(slide, x, y, color, size=0.2):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(size), Inches(size))
    s.fill.solid(); s.fill.fore_color.rgb = RGBColor.from_string(color)
    s.line.color.rgb = RGBColor.from_string("BFBFBF"); s.line.width = Pt(0.5); s.shadow.inherit = False
    return s


def picture(slide, name, x, y, max_w, max_h, alt):
    """在 max_w × max_h 的範圍內放圖：只指定寬度，高度由原始長寬比決定（不拉伸）。回傳 (寬, 高) 吋。"""
    from PIL import Image
    pw, ph = Image.open(FIG / f"{name}.png").size
    w = min(max_w, max_h * pw / ph)
    pic = slide.shapes.add_picture(str(FIG / f"{name}.png"), Inches(x), Inches(y), width=Inches(w))
    assert abs(pic.width / pic.height - pw / ph) < 0.01, "圖片長寬比被改變"
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return w, w * ph / pw


def caption(slide, x, y, w, text, h=0.42):
    return textbox(slide, x, y, w, h, [{"runs": text, "after": 0, "spacing": 1.0}], size=10.5, color=GRAY, name="Figure caption", margin=0)


def tag(label, text, size=14):
    return [(f"{label}｜", {"bold": True, "color": TAG[label], "size": size}), (text, {"size": size})]


def header(label, text=""):
    color = TAG.get(label, NAVY)
    return {"runs": [(label, {"bold": True, "color": color, "size": 15}), (text, {"bold": True, "color": color, "size": 15})], "after": 3}


def bullet(runs, after=4):
    return {"runs": runs, "bullet": True, "after": after}


def new_slide(code, title, sources, notes):
    s = prs.slides.add_slide(prs.slide_layouts[5])          # 「只有標題」版面：保留標題佔位符，合併後大綱可辨識
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(LM), Inches(0.35), Inches(W - LM - RM), Inches(0.8)
    tf = t.text_frame; tf.clear(); tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    add_runs(p, [(f"{code}｜", {"bold": True, "color": MID}), (title, {"bold": True, "color": NAVY})], 28)
    # 頁尾：來源 + 標記說明 + 作者（文字方塊，合併時隨投影片移動）
    textbox(s, LM, 6.82, W - LM - RM, 0.26, [{"runs": [("來源：", {"bold": True, "color": GRAY}), (sources, {})], "after": 0}],
            size=10, color=GRAY, name="Footer sources", margin=0)
    textbox(s, LM, 7.08, 8.6, 0.24, [{"runs": [("標記　", {"bold": True, "color": GRAY}),
                                                 ("觀察", {"bold": True, "color": NAVY}), ("＝資料直接計算　", {}),
                                                 ("推論", {"bold": True, "color": MID}), ("＝合理解釋，未直接驗證　", {}),
                                                 ("待驗證", {"bold": True, "color": AMBER}), ("＝交由 D 以 prompt 分組交叉驗證", {})], "after": 0}],
            size=10, color=GRAY, name="Footer legend", margin=0)
    textbox(s, W - RM - 4.0, 7.08, 4.0, 0.24, [{"runs": "Name That LLM｜C 特徵工程與文體分析｜沈品沅", "align": PP_ALIGN.RIGHT, "after": 0}],
            size=10, color=GRAY, name="Footer author", margin=0)
    s.notes_slide.notes_text_frame.text = notes
    return s


# =====================================================================
# C-1｜Unicode 字形
# =====================================================================
s = new_slide("C-1", "Unicode 字形呈現明顯的模型差異",
              "train.csv 本機計算（analysis.ipynb §6）｜交叉比對：alvinnnnnnnnnn/Name-That-LLM（GitHub EDA）｜背景：Freeburg (2026), arXiv:2603.27006",
              "圖：figures_slides/s1_unicode_glyph_choice.png（原圖 figures/fig02）。\n"
              "來源網址：https://github.com/alvinnnnnnnnnn/Name-That-LLM ；https://arxiv.org/abs/2603.27006\n"
              "數字來源：results/document_features.csv 的 style_* 欄位依模型交叉統計。")
fw, fh = picture(s, "s1_unicode_glyph_choice", LM, CONTENT_TOP, 7.2, 3.72,
                 "堆疊長條圖：18 個模型的撇號、雙引號、em dash 字形使用比例")
caption(s, LM, CONTENT_TOP + fh + 0.03, 7.2, "每列為一個模型（149–150 篇），依每篇「至少出現一次」的字形分類；字元保留原始 Unicode。", h=0.22)
box(s, LM, 5.52, 7.2, 1.16, [
    {"runs": [("沒出現也是線索", {"bold": True, "color": NAVY, "size": 15})], "after": 2},
    {"runs": tag("觀察", "1,647 篇沒有 em dash 的文章中，Google 佔 36.4%（全資料 22.2%）。"), "after": 2},
    {"runs": tag("推論", "「未使用」也會改變提供者機率，但無法區分同樣不用的模型。"), "after": 0},
], name="Callout absence")
textbox(s, 8.0, CONTENT_TOP, W - RM - 8.0, 5.2, [
    header("觀察", "　各提供者的字形習慣"),
    bullet([("Gemini 4 個模型：", {"bold": True}), ("99.3–100% 文章完全沒有 em dash「—」", {})]),
    bullet([("Claude 5 個＋GLM 2 個：", {"bold": True}), ("0 篇使用彎撇號 ’，只用直撇號 '", {})]),
    bullet([("GPT 5 個模型：", {"bold": True}), ("42.0–52.7% 文章使用彎撇號 ’", {})]),
    bullet([("空白 em dash「x — y」", {"bold": True}), ("只出現在 4 個模型：claude-opus-4-6（26.7%）、claude-opus-5（25.3%）與 GLM 兩版（2–3%）", {})], after=10),
    header("推論"),
    bullet([("差異在「用哪一種字形」而不只是用量，在", {}), ("提供者之間", {"bold": True}), ("呈現明顯差異，但同提供者內仍存在版本差異", {})]),
    bullet("成因可能是訓練資料或輸出後處理，本資料無法驗證", after=10),
    header("限制"),
    bullet("資料經 Kaggle 輕微格式清理；隱藏測試集的處理方式未知"),
], name="Findings")

# =====================================================================
# C-2｜TTR vs MATTR
# =====================================================================
s = new_slide("C-2", "MATTR 能降低文章長度對詞彙多樣性的影響",
              "train.csv 本機計算（analysis.ipynb §7）｜Covington & McFall (2010), MATTR, J. Quant. Linguistics 17(2), 94–100（部分查證，見 references.md）",
              "圖：figures_slides/s2_ttr_vs_mattr_length_effect.png（原圖 figures/fig03）。\n"
              "MATTR 視窗 50 詞為本研究自訂；敏感度分析視窗 25 詞，模型排序 ρ = 0.971。\n"
              "Covington & McFall (2010) DOI：https://doi.org/10.1080/09296171003643098（原文未讀，書目經 koRpus 文件確認）。")
textbox(s, LM, CONTENT_TOP, 3.55, 0.35, [{"runs": "文章長度與指標的 Spearman ρ", "after": 0}], size=13, color=GRAY)
for i, (lab, val, col) in enumerate([("TTR", "−0.83", GRAY), ("MATTR", "−0.36", NAVY)]):
    yy = CONTENT_TOP + 0.4 + i * 0.95
    textbox(s, LM, yy, 1.45, 0.8, [{"runs": [(lab, {"bold": True, "color": col})], "after": 0}], size=18, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, LM + 1.45, yy, 2.1, 0.8, [{"runs": [(val, {"bold": True, "color": col})], "after": 0}], size=40, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, LM, 3.85, 3.55, 2.85, [
    header("觀察"),
    bullet("291 篇（10.8%）不足 50 詞，無法套用視窗，改用 TTR 代替（右圖橘點）"),
    bullet("視窗改為 25 詞，模型排序幾乎不變（ρ = 0.971）"),
    bullet("改用 MATTR 後，模型只解釋 6.6% 的變異（題目 39.2%）", after=8),
], name="Findings")
fw, fh = picture(s, "s2_ttr_vs_mattr_length_effect", 4.4, CONTENT_TOP, W - RM - 4.4, 3.7,
                 "散佈圖：文章長度與 TTR、MATTR 的關係（n = 2,699 篇）")
bw, by, bh, gap = (W - RM - 4.4 - 0.3) / 3, 5.35, 1.32, 0.15
box(s, 4.4, by, bw, bh, [{"runs": [("TTR", {"bold": True, "color": NAVY, "size": 15})], "after": 2},
                         {"runs": "不同詞數 ÷ 總詞數。文章越長，常用字重複越多，數值自然下降。"}], name="Def TTR")
box(s, 4.4 + bw + gap, by, bw, bh, [{"runs": [("MATTR", {"bold": True, "color": NAVY, "size": 15})], "after": 2},
                                    {"runs": "以 50 詞視窗逐詞滑動，算每個視窗的 TTR 再平均，較不受長度影響。"}], name="Def MATTR")
box(s, 4.4 + 2 * (bw + gap), by, bw, bh, [{"runs": tag("推論", "比較詞彙多樣性須先控制長度；模型線索有限。"), "after": 3},
                                          {"runs": tag("限制", "MATTR 仍與長度中度相關。")}], fill=TINT_GRAY, name="Inference")

# =====================================================================
# C-3｜變異拆解
# =====================================================================
s = new_slide("C-3", "多數文體特徵的題目效應大於模型效應",
              "train.csv 本機計算（analysis.ipynb §10）｜SciPy friedmanchisquare、false_discovery_control（Benjamini & Hochberg, 1995）",
              "圖：figures_slides/s3_variance_decomposition_12features.png（從 80 個受檢特徵選 12 個；原圖 figures/fig08）。\n"
              "數字來源：results/feature_prompt_controlled_tests.csv。Friedman 檢定 80 個中 67 個 q < 0.05，但區組多時小效果也易顯著，應以 η² 判斷。\n"
              "原圖 fig08 圖例的「篇內隨機性」說法不完整；殘差＝未解釋變異＋無法獨立估計的模型×題目交互作用。")
fw, fh = picture(s, "s3_variance_decomposition_12features", LM, CONTENT_TOP, 7.2, 4.12,
                 "堆疊長條圖：12 個文體特徵的變異拆成模型、題目與殘差")
caption(s, LM, CONTENT_TOP + fh + 0.03, 7.2, "從 80 個受檢特徵中選 12 個代表；完整結果見 figures/fig08。", h=0.22)
box(s, LM, 5.88, 7.2, 0.8, [{"runs": [("平衡區組設計｜", {"bold": True, "color": NAVY}),
                                          ("149 組完整 Prompt × 18 個模型 = 2,682 篇，每組每個模型各 1 篇（p002 缺 1 篇，已排除）", {})], "after": 0}],
    name="Design")
RX = 7.95
textbox(s, RX, CONTENT_TOP - 0.05, 2.1, 0.85, [{"runs": [("5", {"bold": True, "color": NAVY, "size": 44}),
                                                         (" / 80", {"bold": True, "color": GRAY, "size": 26})], "after": 0}], anchor=MSO_ANCHOR.MIDDLE)
textbox(s, RX + 2.1, CONTENT_TOP, W - RM - RX - 2.1, 0.85, [{"runs": [("個特徵的模型效應 > 題目效應", {"bold": True, "color": NAVY}),
                                                                     ("，全部與 em dash 或撇號有關", {})], "after": 0}],
        anchor=MSO_ANCHOR.MIDDLE, name="Key stat")
yy = 2.55
textbox(s, RX, yy - 0.05, W - RM - RX, 0.35, [header("三種變異的意思")], name="Legend header")
for i, (col, lab, txt) in enumerate([
        (NAVY, "模型效應", "：由「哪個模型寫的」解釋的比例"),
        (LIGHT_BLUE, "題目效應", "：由「哪一題」解釋的比例"),
        (LIGHT_GRAY, "殘差", "：未解釋變異＋「模型×題目」交互作用（每格只有 1 篇，兩者無法分開估計）")]):
    top = yy + 0.36 + [0, 0.42, 0.84][i]
    swatch(s, RX, top + 0.06, col)
    textbox(s, RX + 0.3, top, W - RM - RX - 0.3, 0.75, [{"runs": [(lab, {"bold": True}), (txt, {})], "after": 0}])
textbox(s, RX, 4.55, W - RM - RX, 2.15, [
    {"runs": tag("觀察", "平均句長：模型 3.1%、題目 54.2%；文章長度的模型效應僅 1.0%（與 B 一致）"), "after": 6},
    {"runs": tag("推論", "直接用這些特徵分類，容易學到「題目」→ 驗證須依 prompt_id 分組"), "after": 6},
    {"runs": tag("限制", "η² 是描述性效果量，不是準確率；測試集沒有 prompt_id")},
], name="Findings")

# =====================================================================
# C-4｜模型輪廓
# =====================================================================
s = new_slide("C-4", "同提供者模型平均較相似，但存在例外",
              "train.csv 本機計算（analysis.ipynb §9、§10.1）｜交叉比對：Ryqn0/name-that-llm PR #3；jerrythomas/name-that-llm（GitHub）",
              "圖：figures_slides/s4_model_feature_zscore_12features.png（12 個特徵；原圖 figures/fig09 為 31 個）。\n"
              "輪廓相關：每個模型 31 個同題調整 z 分數組成向量，兩兩計算相關（results/model_profile_similarity.csv）。\n"
              "Google 內部 0.632（0.30–0.94）、OpenAI 0.589（0.16–0.81）、Anthropic 0.414（−0.07–0.67）；Claude–GLM 平均 0.564。\n"
              "來源網址：https://github.com/Ryqn0/name-that-llm/pull/3 ；https://github.com/jerrythomas/name-that-llm")
fw, fh = picture(s, "s4_model_feature_zscore_12features", LM, CONTENT_TOP, 6.0, 3.78,
                 "熱力圖：18 個模型在 12 個文體特徵上的同題調整 z 分數")
caption(s, LM, CONTENT_TOP + fh + 0.04, fw, "z 分數：每篇先減去同一題 18 個模型的平均再標準化，取模型平均（2,682 篇）。紅＝高於同題平均，藍＝低於，0＝相同。")
box(s, LM, 5.82, fw, 0.86, [{"runs": [("補充（Fig 07）｜", {"bold": True, "color": NAVY}),
                                        ("2,699 篇中粗體、標題、條列、程式碼、空白行、換行皆為 0；僅 15 篇斜體、5 篇 LaTeX", {})], "after": 0}],
    fill=TINT_GRAY, name="Markdown note")
RX = fw + LM + 0.45
for i, (val, lab) in enumerate([("0.547", "同提供者平均輪廓 r"), ("−0.184", "跨提供者平均輪廓 r")]):
    x0 = RX + i * 2.95
    textbox(s, x0, CONTENT_TOP - 0.05, 2.8, 0.7, [{"runs": [(val, {"bold": True, "color": NAVY if i == 0 else GRAY})], "after": 0}], size=34)
    textbox(s, x0, CONTENT_TOP + 0.62, 2.8, 0.35, [{"runs": lab, "after": 0}], size=13, color=GRAY)
textbox(s, RX, 2.65, W - RM - RX, 4.05, [
    header("觀察"),
    bullet([("Anthropic 內部差異大：", {"bold": True}), ("r = −0.07～0.67（opus-5 與 sonnet-5 最低）", {})]),
    bullet([("跨提供者例外：", {"bold": True}), ("claude-fable-5 與 glm-5.3 的 r = 0.950，是 153 對中最高", {})]),
    bullet("claude-opus-5 短句比例明顯偏高（z = +1.0）", after=8),
    {"runs": tag("推論", "文體主要反映提供者或模型家族的習慣，但提供者不是唯一因素"), "after": 6},
    {"runs": tag("待驗證", "H2：混淆集中在 Claude 與 GLM、Gemini 3.7 與 3.8、GPT-5.6 三個版本之間"), "after": 6},
    {"runs": tag("限制", "輪廓 r 是平均文體傾向的相似度，不等於分類準確率；圖示 12 個特徵，r 以 31 個計算")},
], name="Findings")

# =====================================================================
# C-5｜特徵相關性
# =====================================================================
s = new_slide("C-5", "特徵相關性分析可找出重複資訊",
              "train.csv 本機計算（analysis.ipynb §11）｜SciPy spearmanr 官方文件",
              "圖：figures_slides/s5_feature_correlation_15features.png（正好是 15 對強相關涉及的 15 個特徵）；完整 31×31 見 figures_slides/s5b_feature_correlation_all31.png（兩位小數）。\n"
              "數字來源：results/feature_correlation.csv、feature_correlation_strong_pairs.csv。13 個標點特徵兩兩相關見 s5b。\n"
              "顯示 0.70 但無粗框者（平均句長–長句比例 0.698）四捨五入前未達門檻。")
fw, fh = picture(s, "s5_feature_correlation_15features", LM, CONTENT_TOP - 0.05, 6.3, 5.15,
                 "下三角熱力圖：15 個文體特徵之間的 Spearman 相關係數（兩位小數）")
RX = LM + fw + 0.35
textbox(s, RX, CONTENT_TOP, W - RM - RX, 1.25, [
    {"runs": [("怎麼讀：", {"bold": True, "color": NAVY}), ("每格是兩個特徵的 Spearman ρ（−1～1）；紅＝一起增加，藍＝一增一減，顏色越深越強；粗框＝|ρ| ≥ 0.70（0.70 無框者四捨五入前未達）", {})], "after": 4},
    {"runs": tag("觀察", "31 個特徵、465 對中有 15 對 |ρ| ≥ 0.70，代表組合：")},
], name="How to read")
rows = [("類型", "代表特徵組合", "ρ"),
        ("定義重疊", "問號頻率 – 問句比例", "0.99"),
        ("定義重疊", "TTR – 只出現一次的詞比例", "0.98"),
        ("定義重疊", "句點頻率 – 平均句長", "−0.97"),
        ("定義重疊", "em dash 頻率 – 緊貼 em dash", "0.95"),
        ("長度造成", "句子數 – 文章詞數", "0.90"),
        ("長度造成", "TTR – 文章詞數", "−0.83")]
tbl = s.shapes.add_table(len(rows), 3, Inches(RX), Inches(2.8), Inches(W - RM - RX), Inches(0.3 * len(rows))).table
tbl.columns[0].width, tbl.columns[2].width = Inches(1.25), Inches(0.85)
tbl.columns[1].width = Inches(W - RM - RX) - tbl.columns[0].width - tbl.columns[2].width
for r, row in enumerate(rows):
    tbl.rows[r].height = Inches(0.3)
    for c, val in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if r == 0 else ("FFFFFF" if r % 2 else TINT))
        cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT if c == 2 else PP_ALIGN.LEFT
        add_runs(p, [(val, {"bold": r == 0 or c == 2, "color": "FFFFFF" if r == 0 else BODY})], 13)
textbox(s, RX, 5.0, W - RM - RX, 1.72, [
    {"runs": tag("觀察", "13 個標點特徵的 78 對中，77 對 |ρ| < 0.35"), "after": 4},
    {"runs": tag("推論", "高相關特徵可能存在資訊冗餘，可透過特徵選擇或消融實驗，驗證是否需要同時保留"), "after": 4},
    {"runs": tag("限制", "低相關不代表一定互補；此為特徵之間的相關，不是與模型標籤的關聯或準確率")},
], name="Findings")

# =====================================================================
# C-6｜Mutual Information
# =====================================================================
s = new_slide("C-6", "字形與標點具有較高的模型辨識潛力",
              "train.csv 本機計算（analysis.ipynb §12）｜scikit-learn mutual_info_classif、StratifiedGroupKFold｜Kraskov et al. (2004), Phys. Rev. E 69；Ross (2014), PLOS ONE 9(2)",
              "圖：figures_slides/s6_mutual_information_top10.png（原圖 figures/fig11 為前 30 名）。數字來源：results/feature_importance_mi.csv。\n"
              "fw_indeed 全資料皆為 0，但 MI 估計值為 0.00099（排名 78/79，低於隨機基準 0.024）：sklearn 對連續特徵加入 1e-10 等級的雜訊以打破平手，"
              "常數欄位因此變成純雜訊，kNN 估計量產生小的正偏差；若當作離散特徵計算則為 0。此值為估計雜訊，不影響 41/79 的結論。\n"
              "DOI：https://doi.org/10.1103/PhysRevE.69.066138 ；https://doi.org/10.1371/journal.pone.0087357")
picture(s, "s6_mutual_information_top10", LM, CONTENT_TOP, 7.3, 3.75,
        "橫條圖：Mutual information 前 10 名特徵與隨機基準")
RX = 8.05
textbox(s, RX, CONTENT_TOP, W - RM - RX, 1.25, [
    {"runs": [("MI 是什麼：", {"bold": True, "color": NAVY}), ("知道某特徵的值後，模型標籤的不確定性（熵）減少多少；適用於無順序的類別標籤", {})], "after": 0},
], name="MI definition")
textbox(s, RX, 2.75, 1.85, 0.75, [{"runs": [("11.0%", {"bold": True, "color": NAVY})], "after": 0}], size=34, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, RX + 1.85, 2.75, W - RM - RX - 1.85, 0.75, [{"runs": "最高特徵減少的模型標籤熵（提供者標籤 17.2%）", "after": 0}],
        size=13, color=GRAY, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, RX, 3.6, W - RM - RX, 1.85, [
    {"runs": tag("觀察", "前 6 名皆為字形或標點特徵；79 個特徵中 41 個高於隨機基準"), "after": 5},
    {"runs": tag("限制", "MI 不等於準確率提升；高 MI 特徵可能重複；訓練折排名一致（ρ = 0.83–0.89）不等於測試集泛化")},
], name="Findings")
textbox(s, LM, 5.28, 7.0, 0.34, [{"runs": [("待驗證", {"bold": True, "color": AMBER, "size": 15}),
                                           ("　交給 D 的後續驗證方向（特徵篩選與 scaler 須在訓練折內 fit）", {"bold": True, "color": NAVY, "size": 15})], "after": 0}],
        name="Handoff header")
cw = (W - LM - RM - 0.3) / 3
for i, (h_, txt) in enumerate([("H1", "保留原始 Unicode 的 char n-gram，優於標點正規化後的版本"),
                               ("H2", "混淆集中在 Claude 與 GLM、Gemini 3.7 與 3.8、GPT-5.6 三版本"),
                               ("H3", "手工文體特徵與 n-gram／encoder 融合後，可能產生互補效果並提升 Balanced Accuracy")]):
    box(s, LM + i * (cw + 0.15), 5.6, cw, 0.88, [{"runs": [(f"{h_}　", {"bold": True, "color": AMBER}), (txt, {})], "after": 0}],
        name=f"Hypothesis {h_}", margin=0.1)
textbox(s, LM, 6.53, W - LM - RM, 0.26, [{"runs": [("方法註：", {"bold": True}),
                                                    ("C-3 的 η² 用 80 個特徵、本頁 MI 用 79 個，共用 74 個。η² 另含 6 個稀少特徵；MI 另含 3 個字形類別、1 個不足 50 詞旗標與全為 0 的 fw_indeed（其 MI 0.001 為估計雜訊，低於隨機基準）。", {})],
                                          "after": 0, "spacing": 1.0}], size=10, color=GRAY, name="Method note", margin=0)

out = OUT / "C_stylometric_analysis.pptx"
prs.core_properties.title = "Name That LLM｜C 特徵工程與文體分析"
prs.core_properties.author = "沈品沅"
prs.core_properties.subject = "Week 12 Checkpoint 1｜C 部分"
prs.save(out)
print("saved", out.relative_to(C_DIR), f"{out.stat().st_size / 1e6:.1f} MB")

# =====================================================================
# 選用：--export 以 Microsoft PowerPoint（macOS）開啟並輸出 PDF，再轉成逐頁預覽 PNG
# =====================================================================
import sys
if "--export" in sys.argv:
    import subprocess
    import pymupdf
    pdf = out.with_suffix(".pdf")
    # 安全檢查：若 PowerPoint 已開著同名檔，再 open 只會切到記憶體中的舊版本，匯出會是舊內容；
    # 也不能替使用者關閉（可能有未儲存的修改）→ 直接停止，請使用者先關閉。
    opened = subprocess.run(["osascript", "-e", 'tell application "Microsoft PowerPoint" to get name of every presentation'],
                            capture_output=True, text=True).stdout
    if out.name in opened:
        sys.exit(f"PowerPoint 目前已開啟 {out.name}，請先關閉該檔案再執行 --export（避免匯出記憶體中的舊版本或關閉未儲存的修改）。")
    pdf.unlink(missing_ok=True)
    script = f'''tell application "Microsoft PowerPoint"
        open (POSIX file "{out}")
        delay 4
        set idx to 0
        repeat with i from 1 to count of presentations
            if name of presentation i is "{out.name}" then set idx to i
        end repeat
        if idx is 0 then error "找不到剛開啟的簡報"
        set pres to presentation idx
        set n to count of slides of pres
        save pres in (POSIX file "{pdf}") as save as PDF
        delay 2
        close pres saving no
        return n
    end tell'''
    n = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=180, check=True).stdout.strip()
    print(f"PowerPoint 開啟成功，投影片數 = {n}；PDF：{pdf.relative_to(C_DIR)}")
    prev = OUT / "preview"; prev.mkdir(exist_ok=True)
    for old in prev.glob("slide-*.png"):
        old.unlink()
    d = pymupdf.open(pdf)
    for i, page in enumerate(d, 1):
        page.get_pixmap(dpi=150).save(prev / f"slide-{i}.png")
    print(f"預覽：{d.page_count} 頁 → {prev.relative_to(C_DIR)}/slide-N.png；字型：",
          sorted({f[3].split('+')[-1] for p in d for f in p.get_fonts()}))
