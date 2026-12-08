"""產生 Checkpoint 2｜C 部分簡報：../C_checkpoint2_feature_engineering_slides.pptx（4 頁正文，無封面、無目錄）

- 版面、字型、色票、頁尾沿用 Checkpoint 1（C_stylometric_analysis/make_slides.py）：16:9（13.333 × 7.5 吋），
  中文 Microsoft JhengHei、英數 Arial，所有文字都是可編輯的文字方塊，架構圖用 PowerPoint 原生圖形。
- 圖表來自 figures_slides/（make_slide_figures_cp2.py 由既有 results CSV 繪製），只指定寬度、保留原始長寬比。
- 建置前用既有的 results/*.csv 核對投影片上的每個關鍵數字，不一致就停止（不寫出檔案）。
- 只寫入新檔案，不修改 CP1、CP2、Transformer fusion 的任何既有檔案。
- 執行（在本資料夾內）：../../C_stylometric_analysis/.venv/bin/python make_slides_cp2.py [--export]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
FP = HERE.parents[1]
FIG = HERE / "figures_slides"
OUT_DIR = HERE.parent                                     # FinalProject/C_final_presentation/
CP1R = FP / "C_stylometric_analysis" / "results"
CP2R = FP / "C_checkpoint2_feature_engineering" / "results"
TFR = FP / "C_transformer_fusion" / "results"
OUT = OUT_DIR / "C_checkpoint2_feature_engineering_slides.pptx"

# =====================================================================
# 0. 數字核對：投影片上的數字必須與既有 results/*.csv 一致
# =====================================================================
fd = pd.read_csv(CP2R / "feature_definitions_cp2.csv", encoding="utf-8-sig")
es = pd.read_csv(CP2R / "experiment_summary.csv", encoding="utf-8-sig").set_index("experiment")
pf = pd.read_csv(CP2R / "per_fold_scores_vs_baseline.csv", encoding="utf-8-sig").set_index("experiment")
ic = pd.read_csv(CP2R / "improvement_comparisons.csv", encoding="utf-8-sig").set_index(["from", "to"])
pi = pd.read_csv(CP2R / "stylo_group_permutation_importance.csv", encoding="utf-8-sig")
cost = pd.read_csv(CP2R / "cost_benchmark.csv", encoding="utf-8-sig")
folds = pd.read_csv(CP2R / "folds.csv", encoding="utf-8-sig")
cfg = json.load(open(CP2R / "run_config.json", encoding="utf-8"))
tps = pd.read_csv(TFR / "performance_summary.csv", encoding="utf-8-sig").set_index("key")
tcmp = pd.read_csv(TFR / "comparisons.csv", encoding="utf-8-sig").set_index(["from", "to"])
tcfg = json.load(open(TFR / "run_config.json", encoding="utf-8"))
cp1 = pd.read_csv(CP1R / "document_features.csv")
cp1pc = pd.read_csv(CP1R / "feature_prompt_controlled_tests.csv", index_col=0)

pp = lambda v: round(float(v) * 100, 2)                                   # noqa: E731
ci = lambda f, t: (round(ic.loc[(f, t), "ci_low"] * 100, 2), round(ic.loc[(f, t), "ci_high"] * 100, 2))  # noqa: E731
gcount = fd.groupby(["group_zh", "source"]).size().unstack(fill_value=0)
perm4 = pi[pi.experiment == "E4"].groupby("group_zh").ba_drop_mean.mean() * 100
GEM = [m for m in cp1.model.unique() if m.startswith("gemini")]
no_em = (cp1.p_emdash == 0).groupby(cp1.model).mean()[GEM] * 100
CG = [m for m in cp1.model.unique() if m.startswith(("claude", "glm"))]
within = es.loc["E4", "within_provider_error_share"]

CHECKS = {
    # C-1
    "122 個特徵＝94 CP1＋28 新增": ((len(fd), int((fd.source == "CP1").sum())), (122, 94)),
    "群組數量（CP1, 新增）": ({g: tuple(int(x) for x in gcount.loc[g, ["CP1", "CP2 新增"]]) for g in gcount.index},
                       {"Unicode 字形": (10, 6), "標點頻率": (9, 4), "功能詞": (44, 0), "詞彙多樣性／構詞": (7, 7),
                        "句型": (8, 6), "長度": (2, 5), "排版／其他": (14, 0)}),
    "6 個字形有無指標": (sorted(fd[(fd.source == "CP2 新增") & fd.feature.str.startswith("has_") & (fd.group_zh == "Unicode 字形")].feature),
                  sorted(["has_emdash", "has_emdash_spaced", "has_sq_straight", "has_sq_curly", "has_dq_straight", "has_dq_curly"])),
    "進入模型 119 欄": (int(es.loc["E3", "n_features_mean"]), 119),
    "CP1：Gemini 無 em dash 99.3–100%": ((round(no_em.min(), 1), round(no_em.max(), 0)), (99.3, 100.0)),
    "CP1：Claude＋GLM 彎撇號 0 篇": (int((cp1[cp1.model.isin(CG)].p_sq_curly > 0).sum()), 0),
    "CP1：5/80 個模型效應 > 題目效應": ((int((cp1pc.eta2_model > cp1pc.eta2_prompt).sum()), int(cp1pc.friedman_p.notna().sum())), (5, 80)),
    "萃取 0.35 ms／篇": (round(cost.ms_per_doc.iloc[0], 2), 0.35),
    # C-2
    "Word ≈ 4.1 萬欄、Char ≈ 11.8 萬欄": ((round(es.loc["E1", "n_features_mean"] / 1e4, 1),
                                     round((es.loc["E2", "n_features_mean"] - es.loc["E1", "n_features_mean"]) / 1e4, 1)), (4.1, 11.8)),
    "融合 ≈ 16 萬欄": (round(es.loc["E4", "n_features_mean"] / 1e4), 16),
    "150 prompt，每折 30 個（約 540 篇）": ((folds.prompt_id.nunique(), sorted(set(folds.groupby("fold").prompt_id.nunique())),
                                    folds.fold.value_counts().max()), (150, [30], 540)),
    "內層 GroupKFold(3)、C 0.001–1000": (("GroupKFold(n_splits=3" in cfg["cv"]["inner"], min(cfg["C_grid"]), max(cfg["C_grid"])), (True, 0.001, 1000.0)),
    "bootstrap 2,000 次（prompt 層級）": ((cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["unit"]), (2000, "prompt_id")),
    "12 個實驗": (len(es), 12),
    # C-3
    "BA E2 32.63 → E4 37.49": ((pp(pf.loc["E2", "BA_mean"]), pp(pf.loc["E4", "BA_mean"])), (32.63, 37.49)),
    "E1/E3/E5a/E5b BA": (tuple(pp(pf.loc[e, "BA_mean"]) for e in ["E1", "E3", "E5a", "E5b"]), (28.45, 33.01, 37.12, 33.86)),
    "E2 → E4 +4.85 pp，CI [+3.11, +6.64]，5/5": ((pp(ic.loc[("E2", "E4"), "fold_diff_mean"]), ci("E2", "E4"), int(ic.loc[("E2", "E4"), "folds_improved"])),
                                            (4.85, (3.11, 6.64), 5)),
    "逐折 +2.98 ~ +6.48": ((min(ic.loc[("E2", "E4"), "fold_diffs"].split(";")), max(ic.loc[("E2", "E4"), "fold_diffs"].split(";"))), ("0.0298", "0.0648")),
    "E2 → E3 +0.37（CI [−1.62, +2.34]）": ((pp(ic.loc[("E2", "E3"), "fold_diff_mean"]), ci("E2", "E3")), (0.37, (-1.62, 2.34))),
    "新增 28：僅文體 +1.22（CI [+0.07, +2.44]，5/5）": ((pp(ic.loc[("S1", "E3"), "fold_diff_mean"]), ci("S1", "E3"), int(ic.loc[("S1", "E3"), "folds_improved"])),
                                                  (1.22, (0.07, 2.44), 5)),
    "新增 28：融合 −0.15（CI [−1.15, +0.86]）": ((pp(ic.loc[("S6", "E4"), "fold_diff_mean"]), ci("S6", "E4")), (-0.15, (-1.15, 0.86))),
    "MI 篩選 −0.37（CI [−1.67, +1.00]）": ((pp(ic.loc[("E4", "E5a"), "fold_diff_mean"]), ci("E4", "E5a")), (-0.37, (-1.67, 1.0))),
    "η² 篩選 −3.63（vs E4）": (pp(pf.loc["E5b", "BA_mean"] - pf.loc["E4", "BA_mean"]), -3.63),
    "Linear SVM 也 +5.78": (pp(ic.loc[("S4", "S5"), "fold_diff_mean"]), 5.78),
    # C-4
    "E4 打亂群組 BA 下降": ({k: round(v, 1) for k, v in perm4.items()},
                       {"Unicode 字形": 12.8, "功能詞": 5.9, "標點頻率": 4.3, "句型": 3.5, "詞彙多樣性／構詞": 3.4,
                        "長度": 1.2, "排版／其他": 0.3, "全部文體特徵": 29.3}),
    "T0 32.67 → T1 36.93": ((pp(tps.loc["T0_transformer", "ba_mean"]), pp(tps.loc["T1_transformer_stylo122", "ba_mean"])), (32.67, 36.93)),
    "T0 → T1 +4.26，CI [+2.23, +6.26]，5/5": ((round(tcmp.loc[("T0_transformer", "T1_transformer_stylo122"), "fold_diff_mean_pp"], 2),
                                           (round(tcmp.loc[("T0_transformer", "T1_transformer_stylo122"), "ci95_low_pp"], 2),
                                            round(tcmp.loc[("T0_transformer", "T1_transformer_stylo122"), "ci95_high_pp"], 2)),
                                           int(tcmp.loc[("T0_transformer", "T1_transformer_stylo122"), "folds_improved"])),
                                          (4.26, (2.23, 6.26), 5)),
    "E4 vs T1 −0.56（CI [−2.44, +1.30]）": ((round(tcmp.loc[("E4", "T1_transformer_stylo122"), "fold_diff_mean_pp"], 2),
                                         (round(tcmp.loc[("E4", "T1_transformer_stylo122"), "ci95_low_pp"], 2),
                                          round(tcmp.loc[("E4", "T1_transformer_stylo122"), "ci95_high_pp"], 2))), (-0.56, (-2.44, 1.3))),
    "E2 vs T0 +0.04（無差異）": ((round(tcmp.loc[("E2", "T0_transformer"), "fold_diff_mean_pp"], 2), tcmp.loc[("E2", "T0_transformer"), "verdict"]), (0.04, "無法判定")),
    "RoBERTa 凍結、mean pooling、3 seeds": ((tcfg["encoder"]["name"], tcfg["encoder"]["frozen"], tcfg["head_training"]["seeds"]), ("roberta-base", True, [0, 1, 2])),
    "E4 錯誤 52% 在同提供者內": (round(within * 100), 52),
}
bad = {k: v for k, v in CHECKS.items() if v[0] != v[1]}
assert not bad, f"投影片數字與 results 不一致：{bad}"
print(f"數字核對：{len(CHECKS)} 項全部一致")

# =====================================================================
# 1. 樣式（與 Checkpoint 1 相同）
# =====================================================================
NAVY, MID, BODY, GRAY = "1F3A5F", "3E6FA8", "333333", "6B6B6B"
AMBER, TINT, TINT_GRAY = "8A5A00", "EEF3F9", "F4F4F4"
LIGHT_BLUE, LIGHT_GRAY = "A9C4E6", "D9D9D9"
LATIN, EA = "Arial", "Microsoft JhengHei"
TAG = {"觀察": NAVY, "推論": MID, "限制": GRAY, "結論": NAVY, "下一步": AMBER}
W, H = 13.333, 7.5
LM, RM = 0.5, 0.5
CONTENT_TOP = 1.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
sx = W / 10                                                # 預設範本是 4:3：把母片與版面配置佔位符水平拉到 16:9
for shp in list(prs.slide_master.shapes) + [s for lay in prs.slide_layouts for s in lay.placeholders]:
    shp.left, shp.width = int(shp.left * sx), int(shp.width * sx)
theme_part = prs.slide_master.part.part_related_by(RT.THEME)
xml = theme_part.blob.decode("utf-8")
xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', r"\g<1>Arial", xml)
xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface="Arial"[^>]*/>\s*<a:ea typeface=")[^"]*', r"\g<1>" + EA, xml)
xml = re.sub(r'(<a:font script="Hant" typeface=")[^"]*', r"\g<1>" + EA, xml)
theme_part._blob = xml.encode("utf-8")


def _has_cjk(text):
    return any("⺀" <= ch <= "鿿" or "＀" <= ch <= "￯" or "　" <= ch <= "〿" for ch in text)


def style_run(run, size, color=BODY, bold=False):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, LATIN
    f.color.rgb = RGBColor.from_string(color)
    rPr = run._r.get_or_add_rPr()
    # 純英文 run 標 en-US：否則 PowerPoint 會用中文字型排 ’ — 等中西共用標點（變成全形，don’t 看起來像 don’ t）
    if _has_cjk(run.text):
        rPr.set("lang", "zh-TW"); rPr.set("altLang", "en-US")
    else:
        rPr.set("lang", "en-US"); rPr.set("altLang", "zh-TW")
    latin = rPr.find(qn("a:latin"))
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea")); latin.addnext(ea)
    ea.set("typeface", EA)


def add_runs(p, runs, size, color=BODY):
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, o in runs:
        sz = o.get("size", size)
        for k, seg in enumerate(text.split("\n")):
            if k:   # 段落內換行 <a:br>：不會多出項目符號，也不會套用段後距
                br = p._p.add_br()            # 依 schema 順序插入（在 endParaRPr 之前）
                br.get_or_add_rPr().set("sz", str(int(round(sz * 100))))
            if seg:
                r = p.add_run(); r.text = seg
                style_run(r, sz, o.get("color", color), o.get("bold", False))


def set_bullet(p, indent_in=0.2, color=NAVY):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent_in))); pPr.set("indent", str(-Inches(indent_in)))
    clr = etree.SubElement(pPr, qn("a:buClr")); s = etree.SubElement(clr, qn("a:srgbClr")); s.set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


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


def textbox(slide, x, y, w, h, paras, size=14, color=BODY, name=None, margin=0.04, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill_frame(tb.text_frame, paras, size, color, margin, anchor)
    return tb


def box(slide, x, y, w, h, paras, fill=TINT, size=14, name=None, margin=0.12, anchor=MSO_ANCHOR.TOP, color=BODY, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        shp.line.color.rgb = RGBColor.from_string(line); shp.line.width = Pt(1.25)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    fill_frame(shp.text_frame, paras, size, color, margin, anchor)
    return shp


def arrow(slide, x1, y1, x2, y2, color=GRAY, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color); c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    if name:
        c.name = name
    return c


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


def header(text, color=NAVY, size=15):
    return {"runs": [(text, {"bold": True, "color": color, "size": size})], "after": 3}


def bullet(runs, after=4):
    return {"runs": runs, "bullet": True, "after": after}


def new_slide(code, title, sources, notes):
    s = prs.slides.add_slide(prs.slide_layouts[5])          # 「只有標題」版面：合併後大綱可辨識
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(LM), Inches(0.35), Inches(W - LM - RM), Inches(0.8)
    tf = t.text_frame; tf.clear(); tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    add_runs(p, [(f"{code}｜", {"bold": True, "color": MID}), (title, {"bold": True, "color": NAVY})], 28)
    textbox(s, LM, 6.82, W - LM - RM, 0.26, [{"runs": [("來源：", {"bold": True, "color": GRAY}), (sources, {})], "after": 0}],
            size=10, color=GRAY, name="Footer sources", margin=0)
    textbox(s, LM, 7.08, 8.9, 0.24, [{"runs": [("標記　", {"bold": True, "color": GRAY}),
                                                 ("觀察", {"bold": True, "color": NAVY}), ("＝實驗直接計算　", {}),
                                                 ("推論", {"bold": True, "color": MID}), ("＝合理解釋，未直接驗證　", {}),
                                                 ("｜所有分數皆為 5-Fold GroupKFold 交叉驗證，不是 Kaggle 排行榜成績", {})], "after": 0}],
            size=10, color=GRAY, name="Footer legend", margin=0)
    textbox(s, W - RM - 3.6, 7.08, 3.6, 0.24, [{"runs": "Name That LLM｜C 文體特徵工程｜沈品沅", "align": PP_ALIGN.RIGHT, "after": 0}],
            size=10, color=GRAY, name="Footer author", margin=0)
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, x, y, w, col_w, rows, row_h=0.4, size=12.5, name=None, first_bold=True):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    if name:
        shp.name = name
    tbl = shp.table
    for c, cw in enumerate(col_w):
        tbl.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if r == 0 else ("FFFFFF" if r % 2 else TINT))
            cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (c == 1) else PP_ALIGN.LEFT
            runs = val if isinstance(val, list) else [(val, {})]
            runs = [(t, {**o, "bold": o.get("bold", r == 0 or (first_bold and c == 0)),
                         "color": "FFFFFF" if r == 0 else o.get("color", BODY)}) for t, o in runs]
            add_runs(p, runs, size)
    return tbl


# =====================================================================
# C-1｜文體特徵工程
# =====================================================================
s = new_slide("C-1", "把 LLM 的寫作習慣變成 122 個文體特徵",
              "Checkpoint 1 結果（C_stylometric_analysis/results）｜CP2 feature_definitions_cp2.csv、cost_benchmark.csv｜stylo_features.py 2.0.0",
              "【講者備忘稿｜約 50 秒】\n"
              "Checkpoint 1 發現，最穩定的模型線索是用「哪一種」標點字元：Gemini 幾乎不用 em dash，Claude 和 GLM 從不用彎撇號。這一階段要驗證，這些差異能不能在沒看過的 prompt 上幫助分類。我把 94 個特徵擴充到 122 個，主要補三類：字形有沒有出現、標點出現在哪種句子，以及構詞和長度細項。右邊是七大群組的例子。特別注意，萃取時不做 Unicode 正規化，否則直、彎撇號會被合併，線索就消失了。\n\n"
              "【數據來源】\n"
              "- CP1：C_stylometric_analysis/results/document_features.csv（Gemini 無 em dash 99.3–100%；Claude、GLM 彎撇號 0 篇）、"
              "feature_prompt_controlled_tests.csv（80 個受檢特徵中 5 個 η²_model > η²_prompt）。\n"
              "- 群組與數量：C_checkpoint2_feature_engineering/results/feature_definitions_cp2.csv（122 個＝CP1 94＋新增 28）。\n"
              "- 119 欄：3 個名目字形特徵展開 one-hot、移除全資料常數欄後實際進入模型的欄數（experiment_summary.csv 的 E3 n_features_mean）。\n"
              "- 萃取時間 0.35 ms／篇：cost_benchmark.csv。\n"
              "- 右側範例句為說明用的示意字串，不是資料集原文。\n"
              "- 圖：figures_slides/p1_feature_groups_94_to_122.png（由 feature_definitions_cp2.csv 繪製）。")
# 左上：延續 CP1
box(s, LM, CONTENT_TOP, 5.75, 2.02, [
    header("延續 Checkpoint 1 的發現"),
    {"runs": tag("觀察", "80 個特徵中僅 5 個模型效應 > 題目效應，\n全部與 em dash／撇號有關", 13), "after": 3},
    {"runs": tag("觀察", "Gemini 99.3–100% 文章不用 em dash；\nClaude、GLM 0 篇用彎撇號 ’", 13), "after": 5},
    {"runs": [("研究問題｜", {"bold": True, "color": AMBER, "size": 13}),
              ("這些差異能否在「沒看過的 prompt」上提升分類？", {"bold": True, "size": 13})], "after": 0},
], name="CP1 motivation")
# 左下：94 → 122
textbox(s, LM, 3.67, 5.75, 0.4, [header("為什麼從 94 個擴充到 122 個")], name="Expansion header")
fw, fh = picture(s, "p1_feature_groups_94_to_122", LM, 4.02, 3.6, 2.62,
                 "橫條圖：七大文體特徵群組的特徵數，分成 CP1 沿用與 CP2 新增")
textbox(s, LM + fw + 0.12, 4.08, 5.75 - fw - 0.12, 2.6, [
    bullet([("「沒出現」也是線索", {"bold": True}), ("\n→ 6 個字形有無指標", {})], after=7),
    bullet([("標點出現在哪種句子", {"bold": True}), ("\n→ 6 個句型比例", {})], after=7),
    bullet([("構詞與長度細項", {"bold": True}), ("\n→ 7＋5 個", {})], after=7),
    {"runs": "進入模型：one-hot 展開、\n移除常數欄 → 共 119 欄", "size": 11, "color": GRAY, "after": 0},
], size=12.5, name="Expansion reasons")
# 右：七大群組＋範例
RX = 6.65
textbox(s, RX, CONTENT_TOP - 0.02, W - RM - RX, 0.4, [header("七大特徵群組與文字範例（不做 Unicode 正規化）")], name="Group header")
rows = [("群組", "數量", "具體文字範例（示意）"),
        ("Unicode 字形", "16", [("don't", {"bold": True}), (" vs ", {}), ("don’t", {"bold": True}), ("；", {}), ("x—y", {"bold": True}), (" vs ", {}), ("x — y", {"bold": True})]),
        ("標點頻率", "13", "每 100 詞的逗號、分號；「, and」"),
        ("功能詞", "44", "of、the、this、however 的頻率"),
        ("詞彙多樣性／構詞", "14", [("MATTR；縮寫 ", {}), ("it’s", {}), ("；複合詞 ", {}), ("well-known", {})]),
        ("句型", "14", "平均句長；含 em dash／冒號的句子比例"),
        ("長度", "7", "詞數、字元數、log(詞數)"),
        ("排版／其他", "14", "大寫字母比例、數字頻率")]
table(s, RX, CONTENT_TOP + 0.36, W - RM - RX, [1.95, 0.7, W - RM - RX - 2.65], rows, row_h=0.47, size=12.5, name="Feature groups")
box(s, RX, 5.73, W - RM - RX, 0.95, [
    {"runs": [("成本低｜", {"bold": True, "color": NAVY}), ("只需要 text，萃取 0.35 ms／篇，可直接用在測試集", {})], "after": 2},
    {"runs": [("一致性｜", {"bold": True, "color": NAVY}), ("94 個 CP1 特徵與 CP1 逐篇比對一致", {})], "after": 0},
], fill=TINT_GRAY, size=12.5, name="Cost note")

# =====================================================================
# C-2｜特徵融合與實驗方法
# =====================================================================
s = new_slide("C-2", "三種特徵串接，交給同一個 Logistic Regression",
              "CP2 run_config.json、folds.csv、experiment_summary.csv｜scikit-learn TfidfVectorizer、LogisticRegression、GroupKFold",
              "【講者備忘稿｜約 50 秒】\n"
              "三種特徵各看不同層次：Word TF-IDF 看用詞，Char TF-IDF 看拼寫和標點片段，文體特徵看整篇文章的比例與有無。文體特徵標準化後乘上 1/√d，讓它和 TF-IDF 份量相當，這個權重在實驗前就固定。三者串接後交給同一個 Logistic Regression。驗證用依 prompt_id 分組的 5-Fold GroupKFold，驗證的都是沒看過的題目；所有前處理和超參數 C 都只在訓練折 fit，所以 12 個實驗的分數差異只來自特徵。\n\n"
              "【數據來源】\n"
              "- TF-IDF 設定、內層 CV、C 範圍、bootstrap：C_checkpoint2_feature_engineering/results/run_config.json。\n"
              "- 欄數：experiment_summary.csv 的 n_features_mean（E1 Word ≈ 41,482；E2 − E1 → Char ≈ 118,052；E4 ≈ 159,653）。\n"
              "- 每折 30 個 prompt（539–540 篇）：folds.csv。\n"
              "- 1/√d：文體區塊標準化並截斷 ±5 後乘上 1/√d，使其平均範數約等於 TF-IDF 每列的 L2 範數 1（report_checkpoint2.md §2.3）。")
Y0 = CONTENT_TOP + 0.05
textbox(s, LM, Y0 - 0.05, 8.0, 0.4, [header("特徵融合架構（Early fusion）")], name="Arch header")
# 輸入
box(s, LM, 2.55, 1.75, 1.35, [
    {"runs": [("原始文字", {"bold": True, "color": NAVY, "size": 15})], "align": PP_ALIGN.CENTER, "after": 2},
    {"runs": "text 欄位", "align": PP_ALIGN.CENTER, "after": 2},
    {"runs": [("不做 Unicode\n正規化", {"size": 11.5, "color": GRAY})], "align": PP_ALIGN.CENTER, "after": 0},
], fill=TINT_GRAY, size=13, anchor=MSO_ANCHOR.MIDDLE, name="Input text")
BX, BW, BH = 2.75, 3.95, 0.92
branches = [
    (1.95, "Word TF-IDF", "1–2 gram，轉小寫", "用詞、主題", "≈ 4.1 萬欄", TINT, BODY),
    (2.97, "Char TF-IDF", "1–5 gram，保留大小寫與 Unicode", "拼寫、標點字形片段", "≈ 11.8 萬欄", TINT, BODY),
    (3.99, "Stylometric Features", "122 個 → 119 欄 → 標準化 × 1/√d", "寫作習慣的比例與有無", "119 欄", NAVY, "FFFFFF"),
]
for yb, name, cfg_txt, what, dims, fill, fg in branches:
    sub = "D9E4F2" if fill == NAVY else GRAY
    box(s, BX, yb, BW, BH, [
        {"runs": [(name, {"bold": True, "size": 14, "color": fg}), (f"　{dims}", {"size": 12, "color": sub, "bold": True})], "after": 2},
        {"runs": [(f"{cfg_txt}", {"size": 11.5, "color": fg})], "after": 1},
        {"runs": [("捕捉：", {"size": 11.5, "color": sub, "bold": True}), (what, {"size": 11.5, "color": fg})], "after": 0},
    ], fill=fill, size=12, margin=0.1, anchor=MSO_ANCHOR.MIDDLE, name=f"Branch {name}")
    arrow(s, LM + 1.75, 3.225, BX, yb + BH / 2, name=f"Arrow in {name}")
CX, CW_ = 7.15, 1.55
box(s, CX, 1.95, CW_, 2.96, [
    {"runs": [("串接", {"bold": True, "color": NAVY, "size": 15})], "align": PP_ALIGN.CENTER, "after": 3},
    {"runs": "≈ 16 萬欄", "align": PP_ALIGN.CENTER, "after": 3},
    {"runs": [("稀疏 TF-IDF\n＋稠密文體", {"size": 11.5, "color": GRAY})], "align": PP_ALIGN.CENTER, "after": 0},
], fill=TINT, size=13, anchor=MSO_ANCHOR.MIDDLE, name="Concat")
for yb, *_ in branches:
    arrow(s, BX + BW, yb + BH / 2, CX, yb + BH / 2, name="Arrow to concat")
LX, LW_ = 9.15, 2.0
box(s, LX, 2.55, LW_, 1.35, [
    {"runs": [("Logistic Regression", {"bold": True, "color": "FFFFFF", "size": 14})], "align": PP_ALIGN.CENTER, "after": 2},
    {"runs": [("lbfgs、softmax\nC 由內層 CV 選擇", {"size": 11.5, "color": "FFFFFF"})], "align": PP_ALIGN.CENTER, "after": 0},
], fill=MID, size=12, anchor=MSO_ANCHOR.MIDDLE, name="Classifier")
arrow(s, CX + CW_, 3.225, LX, 3.225, name="Arrow to LR")
OX = 11.6
box(s, OX, 2.55, W - RM - OX, 1.35, [
    {"runs": [("18 類", {"bold": True, "color": NAVY, "size": 16})], "align": PP_ALIGN.CENTER, "after": 2},
    {"runs": [("LLM 標籤", {"size": 11.5, "color": GRAY})], "align": PP_ALIGN.CENTER, "after": 0},
], fill=TINT_GRAY, size=12, anchor=MSO_ANCHOR.MIDDLE, name="Output")
arrow(s, LX + LW_, 3.225, OX, 3.225, name="Arrow to output")
textbox(s, LX, 4.02, W - RM - LX, 0.9, [
    {"runs": [("1/√d：", {"bold": True, "color": NAVY}), ("讓 119 欄文體區塊的大小與 TF-IDF 相當；事前固定，不依驗證分數調整", {})], "after": 0, "spacing": 1.0},
], size=11, color=GRAY, name="Weight note", margin=0)
# 下方三張卡片
cw = (W - LM - RM - 0.3) / 3
cards = [
    ("5-Fold GroupKFold（依 prompt_id）", "同一題的 18 篇一定在同一側：每折 30 個 prompt（約 540 篇），驗證的都是沒看過的題目，與比賽設定一致"),
    ("防止資料洩漏", "TF-IDF 詞彙表、標準化、特徵篩選與 C 都只在訓練折 fit；C 由內層 GroupKFold(3) 從 0.001–1000 選擇；model、prompt_id 不當特徵"),
    ("公平比較", "12 個實驗共用同一組 fold 與同一個分類器，差異只來自特徵；以逐折配對與 prompt 層級 bootstrap 95% CI（2,000 次）判斷"),
]
for i, (h_, txt) in enumerate(cards):
    box(s, LM + i * (cw + 0.15), 5.12, cw, 1.56, [
        {"runs": [(f"{i + 1}　", {"bold": True, "color": AMBER, "size": 15}), (h_, {"bold": True, "color": NAVY, "size": 14.5})], "after": 4},
        {"runs": txt, "after": 0},
    ], size=12.5, margin=0.12, name=f"Method card {i + 1}")

# =====================================================================
# C-3｜特徵工程實驗結果
# =====================================================================
s = new_slide("C-3", "加入文體特徵後 BA 從 32.63% 提升至 37.49%",
              "CP2 per_fold_scores_vs_baseline.csv、improvement_comparisons.csv、experiment_summary.csv（5-Fold GroupKFold OOF）",
              "【講者備忘稿｜約 60 秒】\n"
              "Baseline 的 Word 加 Char TF-IDF 是 32.63%；只用 119 欄文體特徵就有 33.01%，兩者打平。融合後達到 37.49%，提升 4.85 個百分點；右圖 5 折全部改善，95% 信賴區間 3.11 到 6.64，不含 0，換成 Linear SVM 也一樣。沒有幫助的部分也列出來：新增的 28 個特徵在融合後沒有額外效果，兩種特徵選擇也沒有提升，只留「不受題目影響」的特徵反而少了 3.63 個百分點。提醒：這些都是交叉驗證分數，不是 Kaggle 排行榜成績。\n\n"
              "【數據來源】\n"
              "- 各實驗 BA（5 折平均）與逐折分數：C_checkpoint2_feature_engineering/results/per_fold_scores_vs_baseline.csv。\n"
              "- E2 → E4 +4.85 pp、95% CI [+3.11, +6.64]、5/5 折、逐折 +2.98～+6.48：improvement_comparisons.csv。\n"
              "- CI 為 prompt 層級 bootstrap（2,000 次）；重抽時不重新訓練模型，只反映驗證樣本的不確定性。\n"
              "- E2 → E3 +0.37 pp（CI [−1.62, +2.34]）；S1 → E3（僅文體，加入 28 個）+1.22 pp（CI [+0.07, +2.44]，5/5 折）；"
              "S6 → E4（融合，加入 28 個）−0.15 pp（CI [−1.15, +0.86]）；E4 → E5a（MI 篩選）−0.37 pp（CI [−1.67, +1.00]）；"
              "E5b − E4 = −3.63 pp；S4 → S5（Linear SVM 加入文體）+5.78 pp。\n"
              "- 圖：figures_slides/p3_ablation_ba_and_paired_folds.png（由上述 CSV 繪製；原始完整圖為 CP2 figures/fig01、fig02、fig03）。")
fw, fh = picture(s, "p3_ablation_ba_and_paired_folds", LM, CONTENT_TOP, 8.05, 3.65,
                 "左：6 個主要實驗的 Balanced Accuracy 長條圖與各折分數；右：E2 到 E4 的逐折配對折線")
caption(s, LM, CONTENT_TOP + fh + 0.04, fw, "E1–E5b 共用同一組 5 折切分與 Logistic Regression；右圖每條線為同一折，縱軸放大至 30–40%。", h=0.22)
RX = 8.95
textbox(s, RX, CONTENT_TOP - 0.05, W - RM - RX, 0.4, [{"runs": "Balanced Accuracy（5 折平均）", "after": 0}], size=13, color=GRAY)
textbox(s, RX, CONTENT_TOP + 0.3, W - RM - RX, 0.75, [{"runs": [("32.63%", {"bold": True, "color": GRAY, "size": 26}),
                                                                ("  →  ", {"color": GRAY, "size": 22}),
                                                                ("37.49%", {"bold": True, "color": NAVY, "size": 30})], "after": 0}],
        anchor=MSO_ANCHOR.MIDDLE, name="Key stat")
textbox(s, RX, CONTENT_TOP + 1.12, W - RM - RX, 2.1, [
    {"runs": [("+4.85 pp", {"bold": True, "color": NAVY, "size": 20}), ("（E2 → E4）", {"color": GRAY, "size": 13})], "after": 4},
    bullet([("5/5 折", {"bold": True}), ("全部改善（+2.98～+6.48）", {})]),
    bullet([("95% CI ", {}), ("[+3.11, +6.64]", {"bold": True}), ("，不含 0", {})]),
    bullet("換成 Linear SVM 也 +5.78 pp", after=0),
], size=13.5, name="Key result")
box(s, RX, 4.0, W - RM - RX, 0.98, [
    {"runs": tag("觀察", "僅 119 欄文體（33.01%）\n≈ 16 萬欄 TF-IDF（32.63%）", 12.5), "after": 2},
    {"runs": tag("推論", "兩者提供互補資訊", 12.5), "after": 0},
], fill=TINT_GRAY, size=12.5, margin=0.1, name="Complementary")
bw2 = (W - LM - RM - 0.15) / 2
box(s, LM, 5.42, bw2, 1.26, [
    {"runs": [("新增 28 個特徵｜", {"bold": True, "color": NAVY, "size": 14}), ("只在「僅文體」時有幫助", {"bold": True, "size": 14})], "after": 3},
    {"runs": "僅文體：+1.22 pp（CI [+0.07, +2.44]，5/5 折）", "after": 1},
    {"runs": "融合後：−0.15 pp（CI [−1.15, +0.86]）→ 與 Char n-gram 資訊重複", "after": 0},
], size=12.5, margin=0.12, name="New features finding")
box(s, LM + bw2 + 0.15, 5.42, bw2, 1.26, [
    {"runs": [("特徵選擇｜", {"bold": True, "color": NAVY, "size": 14}), ("沒有帶來提升", {"bold": True, "size": 14})], "after": 3},
    {"runs": "MI 篩選（E5a）：−0.37 pp vs E4（CI [−1.67, +1.00]，無差異）", "after": 1},
    {"runs": "η² 篩選（E5b）：只留字形，−3.63 pp → 不受題目影響 ≠ 辨識力高", "after": 0},
], size=12.5, margin=0.12, name="Selection finding")

# =====================================================================
# C-4｜研究發現與 Transformer 融合
# =====================================================================
s = new_slide("C-4", "字形最關鍵，文體特徵對 RoBERTa 同樣有幫助",
              "CP2 stylo_group_permutation_importance.csv、experiment_summary.csv｜C_transformer_fusion performance_summary.csv、comparisons.csv",
              "【講者備忘稿｜約 60 秒】\n"
              "左圖顯示 Unicode 字形最重要，打亂後 BA 下降 12.8 個百分點，其次是功能詞；不過打亂重要性不等於獨特貢獻，不用文體特徵重新訓練只少 4.85 個百分點。右圖用凍結、未微調的 RoBERTa 做同樣比較：加入文體特徵後從 32.67% 提升到 36.93%，5 折都改善，代表文體特徵對深層表示也互補；但它和 TF-IDF 加文體之間沒有顯著差異。限制是只有 150 個 prompt，而且若測試集的字形被正規化，最重要的群組會失效。下一步會針對同家族版本設計特徵，並檢查測試集的字形分布。\n\n"
              "【數據來源】\n"
              "- 群組重要性：C_checkpoint2_feature_engineering/results/stylo_group_permutation_importance.csv（E4，5 折平均 ± SD；全部文體特徵打亂 −29.3 pp）。\n"
              "- 獨特貢獻 4.85 pp：improvement_comparisons.csv（E2 → E4）。\n"
              "- RoBERTa：C_transformer_fusion/results/performance_summary.csv（T0 0.3267、T1 0.3693）、comparisons.csv"
              "（T0 → T1 +4.26 pp，CI [+2.23, +6.26]，5/5 折；E4 → T1 −0.56 pp，CI [−2.44, +1.30]；E2 → T0 +0.04 pp）。\n"
              "- RoBERTa 設定：roberta-base 凍結、mean pooling、最多 512 token、分類頭 3 個 seed 平均；與 CP2 相同的 folds（run_config.json）。\n"
              "- 同提供者錯誤比例 52%：experiment_summary.csv 的 E4 within_provider_error_share。\n"
              "- 圖：figures_slides/p4_stylo_group_permutation_E4.png、p4_stylo_gain_tfidf_vs_roberta.png（原始完整圖為 CP2 fig10、Transformer fusion fig01）。")
textbox(s, LM, CONTENT_TOP - 0.05, 6.0, 0.4, [header("文體特徵重要性（融合模型 E4 中打亂各群組）")], name="Importance header")
fw, fh = picture(s, "p4_stylo_group_permutation_E4", LM, CONTENT_TOP + 0.32, 5.9, 2.72,
                 "橫條圖：融合模型中打亂各文體群組後 Balanced Accuracy 的下降幅度")
caption(s, LM, CONTENT_TOP + 0.32 + fh + 0.03, 5.9,
        "打亂重要性 ≠ 獨特貢獻：不用文體特徵重新訓練（E2）只少 4.85 pp，因為 TF-IDF 可替代部分資訊。", h=0.4)
RX = 6.9
textbox(s, RX, CONTENT_TOP - 0.05, W - RM - RX, 0.4, [header("加入文體特徵前後（凍結 RoBERTa，未微調）")], name="RoBERTa header")
fw2, fh2 = picture(s, "p4_stylo_gain_tfidf_vs_roberta", RX, CONTENT_TOP + 0.32, 4.05, 2.85,
                   "長條圖：TF-IDF 與凍結 RoBERTa 加入文體特徵前後的 Balanced Accuracy")
textbox(s, RX + fw2 + 0.1, CONTENT_TOP + 0.45, W - RM - RX - fw2 - 0.1, 2.75, [
    {"runs": [("RoBERTa＋文體", {"bold": True, "color": NAVY})], "after": 1},
    {"runs": [("+4.26 pp", {"bold": True, "color": NAVY, "size": 18})], "after": 2},
    {"runs": "95% CI\n[+2.23, +6.26]\n5/5 折改善", "after": 8, "spacing": 1.0},
    {"runs": [("vs TF-IDF＋文體", {"bold": True})], "after": 1, "spacing": 1.0},
    {"runs": "−0.56 pp\n無顯著差異", "after": 0, "spacing": 1.0},
], size=11.5, name="RoBERTa stat")
cw = (W - LM - RM - 0.3) / 3
concl = [
    ("結論", NAVY, ["文體特徵與 TF-IDF、RoBERTa 都互補\n（各 +4～5 pp）", "Unicode 字形與功能詞最重要", "萃取成本低：0.35 ms／篇"]),
    ("限制", GRAY, ["CV 分數 ≠ Kaggle 排行榜成績；\n僅 150 個 prompt", "測試集若正規化字形，最重要群組會失效",
                  "52% 錯誤仍在同一提供者內"]),
    ("下一步", AMBER, ["設計區分同家族版本的特徵", "比對測試集與訓練集的字形分布", "融合權重改由內層 CV 選擇"]),
]
for i, (h_, col, items) in enumerate(concl):
    box(s, LM + i * (cw + 0.15), 4.95, cw, 1.73, [
        {"runs": [(h_, {"bold": True, "color": col, "size": 15})], "after": 3},
        *[bullet(t, after=2) for t in items],
    ], fill=TINT if i == 0 else TINT_GRAY, size=12.5, margin=0.12, name=f"Conclusion {h_}")

prs.core_properties.title = "Name That LLM｜Checkpoint 2｜C 文體特徵工程"
prs.core_properties.author = "沈品沅"
prs.core_properties.subject = "Checkpoint 2｜C 部分（4 頁正文）"
assert not OUT.exists() or "--overwrite-own" in sys.argv, f"{OUT.name} 已存在；確認是本腳本產生的檔案後再加 --overwrite-own"
prs.save(OUT)
print("saved", OUT.relative_to(FP), f"{OUT.stat().st_size / 1e6:.2f} MB")

# =====================================================================
# 選用：--export 以 Microsoft PowerPoint（macOS）開啟並輸出 PDF，再轉成逐頁預覽 PNG（與 CP1 相同流程）
# =====================================================================
if "--export" in sys.argv:
    import subprocess
    import pymupdf
    pdf = OUT.with_suffix(".pdf")
    opened = subprocess.run(["osascript", "-e", 'tell application "Microsoft PowerPoint" to get name of every presentation'],
                            capture_output=True, text=True).stdout
    if OUT.name in opened:
        sys.exit(f"PowerPoint 目前已開啟 {OUT.name}，請先關閉該檔案再執行 --export。")
    pdf.unlink(missing_ok=True)
    script = f'''tell application "Microsoft PowerPoint"
        open (POSIX file "{OUT}")
        delay 4
        set idx to 0
        repeat with i from 1 to count of presentations
            if name of presentation i is "{OUT.name}" then set idx to i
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
    print(f"PowerPoint 開啟成功，投影片數 = {n}；PDF：{pdf.relative_to(FP)}")
    prev = HERE / "preview"; prev.mkdir(exist_ok=True)
    for old in prev.glob("slide-*.png"):
        old.unlink()
    d = pymupdf.open(pdf)
    for i, page in enumerate(d, 1):
        page.get_pixmap(dpi=150).save(prev / f"slide-{i}.png")
    print(f"預覽：{d.page_count} 頁 → {prev.relative_to(FP)}/slide-N.png；字型：",
          sorted({f[3].split('+')[-1] for p in d for f in p.get_fonts()}))
