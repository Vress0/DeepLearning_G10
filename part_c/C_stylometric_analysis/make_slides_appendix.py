"""產生 C 部分「研究附錄」（2 頁）：presentation/C_stylometric_analysis_appendix.pptx

- 供老師深入閱讀：完整統計方法、特徵定義、研究限制。與六頁正文分開，不增加正文閱讀負擔。
- 內容全部取自 analysis.ipynb 已輸出的結果與 results/*.csv；建置前核對數字，不一致就停止。
- 執行：.venv/bin/python make_slides_appendix.py [--export]
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

C_DIR = Path(__file__).resolve().parent
assert C_DIR.name == "C_stylometric_analysis"
RES, OUT = C_DIR / "results", C_DIR / "presentation"

# ---- 0. 數字核對 ----
doc = pd.read_csv(RES / "document_features.csv")
pc = pd.read_csv(RES / "feature_prompt_controlled_tests.csv", index_col=0)
mi = pd.read_csv(RES / "feature_importance_mi.csv", index_col=0)
corr = pd.read_csv(RES / "feature_correlation.csv", index_col=0)
sim = pd.read_csv(RES / "model_profile_similarity.csv")
qc = pd.read_csv(RES / "feature_quality_checks.csv", index_col=0)
nb = json.load(open(C_DIR / "analysis.ipynb", encoding="utf-8"))
nb_out = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
nb_src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
cont = mi[~mi.discrete]
CHECKS = {
    "2,699 篇 / 18 模型 / 150 題": ((len(doc), doc.model.nunique(), doc.prompt_id.nunique()), (2699, 18, 150)),
    "149 組完整 → 2,682 篇": (int(doc.groupby("prompt_id").size().eq(18).sum()), 149),
    "平均約 115 詞、約 5 句": ((round(doc.n_words.mean()), round(doc.n_sentences.mean())), (115, 5)),
    "291 篇不足 50 詞 / 42 篇只有 1 句": ((int(doc.mattr_fallback.sum()), int((doc.n_sentences == 1).sum())), (291, 42)),
    "常數 10 個 / 稀少 8 個": ((int(qc.status.str.startswith("constant").sum()), int(qc.status.str.startswith("rare").sum())), (10, 8)),
    "31 個主要特徵 / 465 對": ((len(corr), len(corr) * 30 // 2), (31, 465)),
    "η² 80 個 / q < 0.05 67 個": ((int(pc.friedman_p.notna().sum()), int((pc.friedman_q_BH < 0.05).sum())), (80, 67)),
    "MI 79 個 / 41 個高於基準": ((len(mi), int(mi.above_null.sum())), (79, 41)),
    "MI 共用 74 個（η² 另 6、MI 另 5）": ((len(set(mi.index) & set(pc.index[pc.friedman_p.notna()])),
                                       len(set(pc.index[pc.friedman_p.notna()]) - set(mi.index)), len(set(mi.index) - set(pc.index[pc.friedman_p.notna()]))), (74, 6, 5)),
    "153 對模型": (len(sim), 153),
    "連續特徵隨機基準 0.008–0.034": ((round(cont.null_p95.min(), 3), round(cont.null_p95.max(), 3)), (0.008, 0.034)),
    "fw_indeed MI 0.001、未超過基準": ((round(mi.loc["fw_indeed", "mi_model_mean"], 3), bool(mi.loc["fw_indeed", "above_null"])), (0.001, False)),
    "功能詞 44 個": (len(re.findall(r'"[^"]+"', re.search(r"FUNCTION_WORDS\s*=\s*\[([^\]]*)\]", nb_src).group(1))), 44),
    "MATTR 視窗 50": ("MATTR_WINDOW = 50" in nb_src, True),
    "Notebook 輸出：視窗 25 ρ = 0.971": ("ρ = 0.971" in nb_out, True),
    "Notebook 輸出：Punkt 一致 99.4%": ("99.4%" in nb_out, True),
    "Notebook 輸出：訓練折 ρ 0.83–0.89、重疊 12–14": (("[0.83  0.881 0.886 0.845 0.86 ]" in nb_out, "[14, 12, 14, 13, 13]" in nb_out), (True, True)),
}
bad = {k: v for k, v in CHECKS.items() if v[0] != v[1]}
assert not bad, f"附錄數字與研究結果不一致：{bad}"
print(f"數字核對：{len(CHECKS)} 項全部一致")

# ---- 1. 樣式 ----
NAVY, MID, BODY, GRAY, TINT, LINE = "1F3A5F", "3E6FA8", "333333", "6B6B6B", "EEF3F9", "C9D3E0"
LATIN, EA = "Arial", "Microsoft JhengHei"
W, H, LM, RM = 13.333, 7.5, 0.5, 0.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
for shp in list(prs.slide_master.shapes) + [s for lay in prs.slide_layouts for s in lay.placeholders]:
    shp.left, shp.width = int(shp.left * W / 10), int(shp.width * W / 10)
tp = prs.slide_master.part.part_related_by(RT.THEME)
x = tp.blob.decode("utf-8")
x = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', r"\g<1>Arial", x)
x = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface="Arial"[^>]*/>\s*<a:ea typeface=")[^"]*', r"\g<1>" + EA, x)
x = re.sub(r'(<a:font script="Hant" typeface=")[^"]*', r"\g<1>" + EA, x)
tp._blob = x.encode("utf-8")


def style_run(r, size, color=BODY, bold=False):
    f = r.font; f.size, f.bold, f.name = Pt(size), bold, LATIN; f.color.rgb = RGBColor.from_string(color)
    rPr = r._r.get_or_add_rPr(); rPr.set("lang", "zh-TW"); rPr.set("altLang", "en-US")
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea")); rPr.find(qn("a:latin")).addnext(ea)
    ea.set("typeface", EA)


def fill(tf, paras, size, color=BODY, margin=0.04):
    tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.05; p.space_after = Pt(para.get("after", 3))
        runs = para["runs"] if not isinstance(para["runs"], str) else [(para["runs"], {})]
        if para.get("bullet"):
            pPr = p._p.get_or_add_pPr(); pPr.set("marL", str(Inches(0.18))); pPr.set("indent", str(-Inches(0.18)))
            c = etree.SubElement(pPr, qn("a:buClr")); etree.SubElement(c, qn("a:srgbClr")).set("val", NAVY)
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial"); etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        for text, o in runs:
            r = p.add_run(); r.text = text; style_run(r, o.get("size", size), o.get("color", color), o.get("bold", False))


def textbox(s, x, y, w, h, paras, size=14, color=BODY, name=None, margin=0.04):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill(tb.text_frame, paras, size, color, margin)
    return tb


def new_slide(code, title, sources, notes):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(LM), Inches(0.3), Inches(W - LM - RM), Inches(0.7)
    tf = t.text_frame; tf.clear(); tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.margin_left = tf.margin_right = Inches(0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    for text, color in [(f"{code}｜", MID), (title, NAVY)]:
        r = p.add_run(); r.text = text; style_run(r, 26, color, True)
    textbox(s, LM, 6.95, 9.6, 0.3, [{"runs": [("來源：", {"bold": True}), (sources, {})], "after": 0}], size=10, color=GRAY, name="Footer sources", margin=0)
    textbox(s, W - RM - 3.0, 6.95, 3.0, 0.3, [{"runs": "C 特徵工程與文體分析｜研究附錄", "after": 0}], size=10, color=GRAY, name="Footer author", margin=0)
    s.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(s, x, y, w, col_w, rows, size=12, header_size=13, name=None):
    t = s.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(w), Inches(0.3 * len(rows)))
    if name:
        t.name = name
    tb = t.table
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tb.cell(i, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if i == 0 else ("FFFFFF" if i % 2 else TINT))
            cell.margin_left = cell.margin_right = Inches(0.07); cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.line_spacing = 1.0
            r = p.add_run(); r.text = val
            style_run(r, header_size if i == 0 else size, "FFFFFF" if i == 0 else (NAVY if j == 0 else BODY), i == 0 or j == 0)
    return tb


def card(s, x, y, w, h, title, bullets, name):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.04; shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor.from_string(TINT)
    shp.line.fill.background(); shp.shadow.inherit = False; shp.name = name
    fill(shp.text_frame, [{"runs": [(title, {"bold": True, "color": NAVY, "size": 16})], "after": 6}] +
         [{"runs": b, "bullet": True, "after": 8} for b in bullets], 14, margin=0.18)
    shp.text_frame.vertical_anchor = MSO_ANCHOR.TOP


# =====================================================================
# A-1｜特徵定義與統計方法
# =====================================================================
s = new_slide("A-1", "研究附錄：特徵定義與統計方法",
              "analysis.ipynb §4–§12；results/feature_definitions.csv、feature_quality_checks.csv、feature_importance_mi.csv；完整文獻與查證狀態見 references.md",
              "本頁整理六頁正文背後的特徵設計與統計方法。所有原文只在本機處理；特徵值與統計結果見 results/ 資料夾。\n"
              "名詞：η²＝某因素可解釋的變異比例；Kendall's W＝同一題內各模型排名在不同題目間的一致性（0～1）；BH＝Benjamini–Hochberg 多重比較校正；"
              "MI＝Mutual Information，單位 nats；StratifiedGroupKFold＝依 prompt_id 分組、同一題不會同時出現在訓練與驗證折。")
textbox(s, LM, 1.12, 6.0, 0.4, [{"runs": [("特徵定義", {"bold": True, "color": NAVY, "size": 17})], "after": 0}])
table(s, LM, 1.55, 6.05, [1.0, 3.75, 1.3], [
    ("類別", "定義（每篇計算）", "設定／數量"),
    ("標點頻率", "符號次數 ÷ 詞數 × 100；保留原始 Unicode，不正規化（區分直撇號 ' 與彎撇號 ’、緊貼與空白 em dash）", "14 種標點＋em dash 緊貼／空白"),
    ("字形類別", "撇號、雙引號、em dash 的寫法：沒有／直式或緊貼／彎式或空白／混用（名目類別）", "3 個名目特徵"),
    ("詞彙", "平均單字長度、TTR、只出現一次的詞比例、MATTR（50 詞視窗、每次滑動 1 詞；不足 50 詞改用 TTR 並標記）、功能詞比例、轉折連接詞", "功能詞清單 44 個"),
    ("句型", "NLTK Punkt 切句：句數、平均句長、句長標準差與變異係數、最長句、短句（≤10 詞）與長句（≥35 詞）比例", "與 regex 切句一致率 99.4%"),
    ("排版", "Markdown 標記、換行、段落、LaTeX、數學 Unicode、數字與大寫比例", "常數 10 個、稀少 8 個（<1% 文章）"),
], name="Feature definitions")
textbox(s, 6.85, 1.12, 5.98, 0.4, [{"runs": [("統計方法", {"bold": True, "color": NAVY, "size": 17})], "after": 0}])
table(s, 6.85, 1.55, 5.98, [1.3, 2.8, 1.88], [
    ("用於", "方法", "資料／設定"),
    ("C-3 題目控制", "η² 拆解（模型＋題目＋殘差；每格 1 篇，交互作用併入殘差）；Friedman 檢定＋Kendall's W，BH 校正", "149 組 × 18 模型 = 2,682 篇；80 個特徵"),
    ("C-4 風格輪廓", "同題調整 z 分數（減去同題平均再標準化）→ 模型平均 → 模型兩兩相關", "31 個特徵、153 對"),
    ("C-5 特徵相關", "Spearman ρ；model 是無順序類別，不與數值特徵算相關", "31 個主要特徵、465 對"),
    ("C-6 關聯強度", "mutual_info_classif（kNN，k = 3，5 個 seed 平均）；隨機基準＝打亂標籤 20 次的 95 百分位", "79 個特徵，41 個高於基準"),
    ("防洩漏示範", "只用訓練折計算 MI（StratifiedGroupKFold，依 prompt_id 分 5 折）", "排名與全資料 ρ = 0.83–0.89"),
    ("敏感度", "MATTR 視窗 25 詞 vs 50 詞", "模型排序 ρ = 0.971"),
], name="Methods")
textbox(s, LM, 6.2, W - LM - RM, 0.65, [
    {"runs": [("特徵數量：", {"bold": True, "color": NAVY}),
              ("主要特徵 31 個（排除常數、稀少特徵與功能詞個別頻率）。η² 用 80 個＝31 個主要特徵＋6 個稀少特徵＋43 個有變化的功能詞；"
               "MI 用 79 個＝31 個主要特徵＋3 個字形類別＋1 個不足 50 詞旗標＋44 個功能詞（含全為 0 的 fw_indeed）。兩者共用 74 個。", {})], "after": 0}],
    size=12.5, name="Feature counts", margin=0)

# =====================================================================
# A-2｜研究限制
# =====================================================================
s = new_slide("A-2", "研究附錄：研究限制與資料注意事項",
              "analysis.ipynb §3、§7–§12；QA_report.md；references.md（逐項標示已查證、部分查證、未能查證）",
              "本頁限制已分別以一行摘要寫在正文各頁的「限制」列；這裡集中完整說明。fw_indeed 的 MI 估計值詳見 presentation/QA_report.md 第 4 節。")
cw = (W - LM - RM - 0.4) / 3
cards = [
    ("資料本身", [
        "官方做過輕微格式清理：2,699 篇都沒有換行、段落、粗體、標題或條列，只有 15 篇斜體、5 篇 LaTeX → 無法分析 Markdown 與分段習慣",
        "文章短（平均約 115 詞、約 5 句）：句長變化估計不穩定；42 篇只有 1 句，291 篇不足 50 詞",
        "隱藏測試集使用新題目，格式處理方式未知；字形特徵可能受處理流程影響",
    ]),
    ("統計方法", [
        "η² 與 Friedman：每格只有 1 篇，交互作用無法與誤差分開；區組多時小效果也會顯著，應以效果量判讀",
        "測試集沒有 prompt_id，同題調整只能用於分析，不能用於預測",
        "MI 是單變量、描述性指標，不等於準確率；高 MI 特徵可能重複。類別與連續特徵的估計方式不同，跨類型比較僅供參考",
        "連續特徵的隨機基準介於 0.008–0.034 nats；全為 0 的 fw_indeed 也有 0.001 的估計雜訊，因此以隨機基準判讀",
        "訓練折內排名一致，不等於測試集泛化",
    ]),
    ("範圍與來源", [
        "沒有訓練分類模型；所有「辨識潛力」都是描述性指標（η²、W、MI），準確率交由 D 以 prompt_id 分組交叉驗證",
        "Punkt 在引號、縮寫、LaTeX 附近可能誤切；MATTR 50 詞視窗為本研究自訂（已做 25 詞敏感度檢查）",
        "Kaggle 官方頁面無法以自動工具讀取，相關描述取自任務說明與專題研究筆記；Covington & McFall (2010) 原文未讀",
        "原文只在本機處理，未上傳任何外部服務",
    ]),
]
for i, (title, bullets) in enumerate(cards):
    card(s, LM + i * (cw + 0.2), 1.25, cw, 5.0, title, bullets, name=f"Limits {i+1}")

out = OUT / "C_stylometric_analysis_appendix.pptx"
prs.core_properties.title = "Name That LLM｜C 特徵工程與文體分析（研究附錄）"
prs.core_properties.author = "沈品沅"
prs.save(out)
print("saved", out.relative_to(C_DIR))

if "--export" in sys.argv:
    from slide_export import export_pdf_and_previews
    fonts = export_pdf_and_previews(out, OUT / "preview_appendix")
    assert set(fonts) <= {"Arial-BoldMT", "ArialMT", "MicrosoftJhengHeiBold", "MicrosoftJhengHeiRegular"}, f"出現替代字型：{fonts}"
