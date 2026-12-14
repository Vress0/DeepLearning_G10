"""
stylo_features.py — Name That LLM 文體特徵萃取模組（Checkpoint 2，C｜特徵工程）

設計原則
--------
1. **只讀 `text`**：不使用 `model`、`prompt_id`、`id`，因此可直接套用在沒有 prompt_id 的測試集。
2. **保留原始 Unicode**：不轉小寫原文、不統一引號／破折號、不做 Unicode 正規化。
   `'` 與 `’`、`"` 與 `“ ”`、`-`、`–`、`—` 各自計數（Checkpoint 1 發現字形選擇是最強線索）。
   只有在計算「詞彙」特徵時才把詞轉小寫。
3. **無狀態（stateless）**：每篇文章的特徵只由該篇文字決定，不學習任何資料統計量，
   所以可以先對全部文章計算，再在每個 fold 內 fit scaler／特徵選擇，不會造成資料洩漏。
4. **Checkpoint 1 相容**：`extract_cp1_features()` 與 `C_stylometric_analysis/analysis.ipynb`
   第 4 節的定義逐行相同（Notebook 會以 CP1 的 `document_features.csv` 驗證數值一致）。
   Checkpoint 2 新增的特徵放在 `extract_cp2_extra_features()`，名稱與定義見 FEATURE_GROUPS。

用法
----
>>> from stylo_features import extract_features, extract_dataframe
>>> f = extract_features("It’s a test—really.")
>>> feats = extract_dataframe(df["text"])           # pandas DataFrame，一列一篇
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

__version__ = "2.0.0"

# ---------------------------------------------------------------------------
# NLTK Punkt 切句模型：放在專案資料夾內的 nltk_data/（與 CP1 相同的模型檔）
# ---------------------------------------------------------------------------
_NLTK_READY = False


def _ensure_punkt(nltk_dir: str | Path | None = None) -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk

    nltk_dir = Path(nltk_dir) if nltk_dir else Path(__file__).resolve().parent / "nltk_data"
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:  # 只下載切句模型，不上傳任何資料
        nltk.download("punkt_tab", download_dir=str(nltk_dir), quiet=True)
    _NLTK_READY = True


# ---------------------------------------------------------------------------
# 常數（與 CP1 完全相同）
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")

FUNCTION_WORDS = [
    "the", "a", "an",
    "of", "in", "to", "for", "with", "on", "by", "from", "as", "into",
    "and", "but", "or", "yet", "so", "nor",
    "that", "which", "while", "although", "because", "when", "if",
    "it", "this", "these", "its", "we", "our", "you", "i", "they",
    "not",
    "however", "thus", "therefore", "moreover", "instead", "rather", "indeed", "even",
]
CONNECTIVES = {"however", "thus", "therefore", "moreover", "furthermore", "consequently", "nevertheless",
               "nonetheless", "hence", "instead", "indeed", "meanwhile", "yet", "but", "although", "though", "whereas"}
CONJ_START = {"and", "but", "yet", "so", "or", "nor"}
MATTR_WINDOW = 50

RX = {
    "emdash_spaced": re.compile(r"\s—\s"),
    "emdash_tight": re.compile(r"\S—\S"),
    "paren": re.compile(r"(?<!\\)\("),
    "md_bold": re.compile(r"\*\*[^*\n]+?\*\*|__[^_\n]+?__"),
    "md_italic": re.compile(r"(?<![*\w])\*(?![\s*])[^*\n]+?(?<!\s)\*(?![*\w])|(?<![_\w])_(?![\s_])[^_\n]+?(?<!\s)_(?![_\w])"),
    "md_heading": re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+\S"),
    "md_ul": re.compile(r"(?m)^[ \t]*[-*+•][ \t]+\S"),
    "md_ol": re.compile(r"(?m)^[ \t]*\d{1,2}[.)][ \t]+\S"),
    "md_code_fence": re.compile(r"```|~~~"),
    "md_inline_code": re.compile(r"(?<!`)`[^`\n]+`(?!`)"),
    "blank_lines": re.compile(r"\n[ \t]*\n"),
    "latex_inline": re.compile(r"\\\(|\\\[|\$[^$\n]+\$"),
    "unicode_math": re.compile(r"[−⁻⁺∞°→×≈≤≥]"),
    "digits": re.compile(r"\d+"),
}

# CP2 新增用的 regex
RX2 = {
    "contraction": re.compile(r"[A-Za-z]+['’](?:s|t|re|ve|ll|d|m)\b", re.IGNORECASE),
    "hyphen_compound": re.compile(r"[A-Za-z]+-[A-Za-z]+"),
    "comma_and": re.compile(r",\s+and\b"),            # 牛津逗號／並列句的 ", and"
    "colon_list": re.compile(r":\s+[a-z]"),          # 句中冒號後接小寫（說明式冒號）
    "sent_end_quote": re.compile(r"[.?!][\"”’']\s*$"),
}


def style_code(a: int, b: int) -> int:
    """字形選擇的名目編碼：0 兩者皆無、1 只有 a、2 只有 b、3 混用。"""
    return 0 if a == 0 and b == 0 else 1 if b == 0 else 2 if a == 0 else 3


def mattr(tokens: list[str], w: int = MATTR_WINDOW) -> tuple[float, int]:
    """Moving-Average TTR（Covington & McFall, 2010）。少於 w 詞時退回整篇 TTR，並回傳 fallback=1。"""
    n = len(tokens)
    if n < w:
        return len(set(tokens)) / n, 1
    cnt = Counter(tokens[:w])
    ttrs = [len(cnt) / w]
    for i in range(w, n):
        out, inn = tokens[i - w], tokens[i]
        cnt[out] -= 1
        if cnt[out] == 0:
            del cnt[out]
        cnt[inn] += 1
        ttrs.append(len(cnt) / w)
    return float(np.mean(ttrs)), 0


def split_sentences(text: str) -> list[str]:
    """NLTK Punkt 英文切句；丟棄不含任何詞的片段（與 CP1 相同）。"""
    _ensure_punkt()
    from nltk.tokenize import sent_tokenize

    return [s for s in sent_tokenize(text, language="english") if WORD_RE.search(s)]


# ---------------------------------------------------------------------------
# CP1 特徵（定義與 C_stylometric_analysis/analysis.ipynb 第 4 節逐行相同）
# ---------------------------------------------------------------------------
def extract_cp1_features(text: str, sents: list[str] | None = None) -> dict:
    t = text
    words = WORD_RE.findall(t)
    n = len(words)
    if n == 0:
        raise ValueError("文章沒有任何 word token，無法計算每 100 詞頻率")
    per100 = lambda c: c / n * 100  # noqa: E731
    lw = [w.lower() for w in words]
    cnt = Counter(lw)
    f: dict = {"n_words": n}
    # --- 標點（每 100 詞） ---
    f["p_comma"] = per100(t.count(","))
    f["p_period"] = per100(t.count("."))
    f["p_colon"] = per100(t.count(":"))
    f["p_semicolon"] = per100(t.count(";"))
    f["p_paren"] = per100(len(RX["paren"].findall(t)))
    f["p_question"] = per100(t.count("?"))
    f["p_exclam"] = per100(t.count("!"))
    dq_s, dq_c = t.count('"'), t.count("“") + t.count("”")
    sq_s, sq_c = t.count("'"), t.count("‘") + t.count("’")
    f["p_dq_straight"], f["p_dq_curly"] = per100(dq_s), per100(dq_c)
    f["p_sq_straight"], f["p_sq_curly"] = per100(sq_s), per100(sq_c)
    f["p_hyphen"] = per100(t.count("-"))
    f["p_endash"] = per100(t.count("–"))
    f["p_emdash"] = per100(t.count("—"))
    em_sp, em_ti = len(RX["emdash_spaced"].findall(t)), len(RX["emdash_tight"].findall(t))
    f["p_emdash_spaced"], f["p_emdash_tight"] = per100(em_sp), per100(em_ti)
    f["style_apostrophe"] = style_code(sq_s, sq_c)
    f["style_dquote"] = style_code(dq_s, dq_c)
    f["style_emdash"] = style_code(em_ti, em_sp)
    # --- 詞彙 ---
    f["avg_word_len"] = float(np.mean([len(w) for w in words]))
    f["ttr"] = len(cnt) / n
    f["hapax_ratio"] = sum(1 for v in cnt.values() if v == 1) / n
    f["mattr50"], f["mattr_fallback"] = mattr(lw)
    f["function_word_share"] = sum(cnt[w] for w in FUNCTION_WORDS) / n
    f["connective_rate"] = per100(sum(cnt[w] for w in CONNECTIVES))
    for w in FUNCTION_WORDS:
        f[f"fw_{w}"] = per100(cnt[w])
    # --- 句型 ---
    if sents is None:
        sents = split_sentences(t)
    slen = np.array([len(WORD_RE.findall(s)) for s in sents])
    f["n_sentences"] = len(sents)
    f["sent_len_mean"] = float(slen.mean())
    f["sent_len_std"] = float(slen.std(ddof=0))
    f["sent_len_cv"] = f["sent_len_std"] / f["sent_len_mean"]
    f["sent_len_max"] = int(slen.max())
    f["short_sent_share"] = float(np.mean(slen <= 10))
    f["long_sent_share"] = float(np.mean(slen >= 35))
    f["question_sent_share"] = float(np.mean([s.rstrip().rstrip('"”’)').endswith("?") for s in sents]))
    first = [WORD_RE.findall(s)[0].lower() for s in sents]
    f["conj_start_share"] = float(np.mean([w in CONJ_START for w in first]))
    # --- 結構與排版 ---
    f["n_paragraphs"] = len([p for p in re.split(r"\n[ \t]*\n", t) if p.strip()])
    f["newline_per_100w"] = per100(t.count("\n"))
    for k in ["md_bold", "md_italic", "md_heading", "md_ul", "md_ol", "md_code_fence", "md_inline_code",
              "blank_lines", "latex_inline", "unicode_math"]:
        f[k] = len(RX[k].findall(t))
    f["digit_per_100w"] = per100(len(RX["digits"].findall(t)))
    letters = [c for c in t if c.isalpha()]
    f["capital_ratio"] = sum(c.isupper() for c in letters) / len(letters)
    return f


# ---------------------------------------------------------------------------
# CP2 新增特徵：長度細項、句型、構詞、字形「有無」指標
# ---------------------------------------------------------------------------
def extract_cp2_extra_features(text: str, sents: list[str] | None = None) -> dict:
    t = text
    words = WORD_RE.findall(t)
    n = len(words)
    per100 = lambda c: c / n * 100  # noqa: E731
    if sents is None:
        sents = split_sentences(t)
    n_s = len(sents)
    wl = np.array([len(w) for w in words])
    f: dict = {}
    # --- 長度（字元數）---
    f["n_chars"] = len(t)
    f["n_chars_no_space"] = len(t) - t.count(" ")
    f["log_n_words"] = float(np.log(n))
    f["chars_per_sentence"] = len(t) / n_s
    # --- 詞長分布 ---
    f["short_word_share"] = float(np.mean(wl <= 3))       # 功能詞為主
    f["long_word_share"] = float(np.mean(wl >= 8))        # 學術／技術詞
    f["word_len_std"] = float(wl.std(ddof=0))
    # --- 構詞與縮寫 ---
    f["contraction_rate"] = per100(len(RX2["contraction"].findall(t)))
    f["hyphen_compound_rate"] = per100(len(RX2["hyphen_compound"].findall(t)))
    f["comma_and_rate"] = per100(len(RX2["comma_and"].findall(t)))
    f["colon_lower_rate"] = per100(len(RX2["colon_list"].findall(t)))
    f["non_ascii_letter_rate"] = per100(sum(1 for c in t if c.isalpha() and not c.isascii()))
    f["capitalized_word_share"] = float(np.mean([w[0].isupper() for w in words]))
    # --- 句型 ---
    f["comma_per_sentence"] = t.count(",") / n_s
    f["exclam_sent_share"] = float(np.mean([s.rstrip().rstrip('"”’)').endswith("!") for s in sents]))
    f["semicolon_sent_share"] = float(np.mean([";" in s for s in sents]))
    f["colon_sent_share"] = float(np.mean([":" in s for s in sents]))
    f["emdash_sent_share"] = float(np.mean(["—" in s for s in sents]))
    f["quote_end_sent_share"] = float(np.mean([bool(RX2["sent_end_quote"].search(s.rstrip())) for s in sents]))
    f["single_sentence_doc"] = int(n_s == 1)
    # --- 字形「有無」指標（CP1：未使用某符號本身也帶有提供者資訊）---
    f["has_emdash"] = int("—" in t)
    f["has_emdash_spaced"] = int(bool(RX["emdash_spaced"].search(t)))
    f["has_sq_straight"] = int("'" in t)
    f["has_sq_curly"] = int(("’" in t) or ("‘" in t))
    f["has_dq_straight"] = int('"' in t)
    f["has_dq_curly"] = int(("“" in t) or ("”" in t))
    f["has_semicolon"] = int(";" in t)
    f["has_colon"] = int(":" in t)
    return f


def extract_features(text: str) -> dict:
    """單篇文章 → CP1 + CP2 全部文體特徵（dict）。句子只切一次。"""
    sents = split_sentences(text)
    f = extract_cp1_features(text, sents)
    f.update(extract_cp2_extra_features(text, sents))
    return f


def extract_dataframe(texts: Iterable[str]) -> pd.DataFrame:
    """多篇文章 → DataFrame（一列一篇，欄位順序固定）。"""
    rows = [extract_features(t) for t in texts]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 特徵群組（供消融、重要性分析與報告使用）
# ---------------------------------------------------------------------------
NOMINAL_FEATURES = ["style_apostrophe", "style_dquote", "style_emdash"]   # 0–3 名目編碼，建模時做 one-hot

FEATURE_GROUPS: dict[str, list[str]] = {
    "length": ["n_words", "log_n_words", "n_chars", "n_chars_no_space", "n_sentences", "chars_per_sentence",
               "single_sentence_doc"],
    "punctuation_rate": ["p_comma", "p_period", "p_colon", "p_semicolon", "p_paren", "p_question", "p_exclam",
                         "p_hyphen", "p_endash", "comma_and_rate", "colon_lower_rate", "has_semicolon", "has_colon"],
    "unicode_glyph": ["p_dq_straight", "p_dq_curly", "p_sq_straight", "p_sq_curly", "p_emdash", "p_emdash_spaced",
                      "p_emdash_tight", "style_apostrophe", "style_dquote", "style_emdash",
                      "has_emdash", "has_emdash_spaced", "has_sq_straight", "has_sq_curly",
                      "has_dq_straight", "has_dq_curly"],
    "lexical": ["avg_word_len", "word_len_std", "short_word_share", "long_word_share", "ttr", "hapax_ratio",
                "mattr50", "mattr_fallback", "function_word_share", "connective_rate", "contraction_rate",
                "hyphen_compound_rate", "capitalized_word_share", "non_ascii_letter_rate"],
    "function_words": [f"fw_{w}" for w in FUNCTION_WORDS],
    "sentence": ["sent_len_mean", "sent_len_std", "sent_len_cv", "sent_len_max", "short_sent_share",
                 "long_sent_share", "question_sent_share", "conj_start_share", "comma_per_sentence",
                 "exclam_sent_share", "semicolon_sent_share", "colon_sent_share", "emdash_sent_share",
                 "quote_end_sent_share"],
    "format_typography": ["n_paragraphs", "newline_per_100w", "md_bold", "md_italic", "md_heading", "md_ul",
                          "md_ol", "md_code_fence", "md_inline_code", "blank_lines", "latex_inline",
                          "unicode_math", "digit_per_100w", "capital_ratio"],
}
CP2_NEW_FEATURES = list(extract_cp2_extra_features("A test. Another one.").keys())
ALL_FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
FEATURE_TO_GROUP = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}

FEATURE_GROUP_LABELS_ZH = {
    "length": "長度", "punctuation_rate": "標點頻率", "unicode_glyph": "Unicode 字形",
    "lexical": "詞彙多樣性／構詞", "function_words": "功能詞", "sentence": "句型", "format_typography": "排版／其他",
}


def feature_definitions() -> pd.DataFrame:
    """特徵名稱、群組、來源（CP1／CP2 新增）、型態。"""
    rows = []
    for c in ALL_FEATURES:
        rows.append({
            "feature": c,
            "group": FEATURE_TO_GROUP[c],
            "group_zh": FEATURE_GROUP_LABELS_ZH[FEATURE_TO_GROUP[c]],
            "source": "CP2 新增" if c in CP2_NEW_FEATURES else "CP1",
            "type": "nominal(0-3, one-hot)" if c in NOMINAL_FEATURES else
                    "binary" if c.startswith("has_") or c in ("single_sentence_doc", "mattr_fallback") else "numeric",
        })
    return pd.DataFrame(rows)


def _self_test() -> None:
    """以已知答案的短句檢查計算正確（與 CP1 單元測試相同，並加入 CP2 新增特徵）。"""
    toy = 'It’s a test—really. We said "yes"; then: (maybe) why? Don\'t stop – ever! The end *now* is **bold**.'
    ft = extract_features(toy)
    toy_words = WORD_RE.findall(toy)
    assert toy_words[0] == "It’s" and "Don't" in toy_words and len(toy_words) == 18
    assert ft["style_apostrophe"] == 3
    assert ft["style_emdash"] == 1
    assert ft["p_emdash_tight"] == ft["p_emdash"] == 1 / 18 * 100
    assert ft["p_endash"] == 1 / 18 * 100 and ft["p_question"] == 1 / 18 * 100
    assert ft["md_italic"] == 1 and ft["md_bold"] == 1
    assert ft["n_sentences"] == 4, split_sentences(toy)
    assert abs(mattr(["x"] * 60)[0] - 1 / 50) < 1e-12 and mattr([str(i) for i in range(60)])[0] == 1.0
    assert mattr(["a", "b", "a"]) == (2 / 3, 1)
    assert extract_features(r"Let \(x\) (one) be")["p_paren"] == 25.0
    # CP2 新增
    assert ft["n_chars"] == len(toy)
    assert ft["contraction_rate"] == 2 / 18 * 100          # It’s, Don't
    assert ft["has_sq_curly"] == 1 and ft["has_sq_straight"] == 1 and ft["has_emdash_spaced"] == 0
    assert ft["has_dq_straight"] == 1 and ft["has_dq_curly"] == 0
    assert ft["exclam_sent_share"] == 0.25 and ft["question_sent_share"] == 0.25
    assert ft["semicolon_sent_share"] == 0.25 and ft["emdash_sent_share"] == 0.25
    assert ft["single_sentence_doc"] == 0
    assert extract_features("A well-known idea — truly.")["has_emdash_spaced"] == 1
    assert extract_features("A well-known idea — truly.")["hyphen_compound_rate"] == 1 / 4 * 100   # well-known 算 1 詞，共 4 詞
    assert set(ft) == set(ALL_FEATURES), set(ft) ^ set(ALL_FEATURES)


if __name__ == "__main__":
    _self_test()
    print(f"stylo_features {__version__}: self-test passed; {len(ALL_FEATURES)} features "
          f"({len(ALL_FEATURES) - len(CP2_NEW_FEATURES)} CP1 + {len(CP2_NEW_FEATURES)} CP2 新增)")
