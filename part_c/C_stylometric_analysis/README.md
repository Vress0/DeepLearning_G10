# C_stylometric_analysis — Name That LLM：特徵工程與文體分析

Week 12 Checkpoint 1，C 部分（沈品沅）。接續組員 B「文章長度無法區分模型」的結論，分析標點、詞彙、句型、排版等文體特徵能否辨識 18 種 LLM。

- **只處理 C 部分**：特徵設計、文體比較、特徵關聯性。**不訓練分類模型**（D 的工作），也不重做 B 的類別分布與長度直方圖。
- **資料安全**：原始 `train.csv` 唯讀（Notebook 以 MD5 驗證前後一致）；原文只在本機處理，沒有送往任何外部服務。

## 資料夾結構

```text
C_stylometric_analysis/
├── README.md                 本檔
├── analysis.ipynb            主 Notebook（繁中說明，已執行，含全部輸出）
├── requirements.txt          已驗證的套件版本
├── research_findings.md      研究發現（觀察／推論／待驗證假設分開）
├── slide_content.md          6 頁簡報內容（Week 12 繳交版，可獨立閱讀）
├── make_slide_figures.py     從 results/*.csv 產生簡報專用圖（不讀原文）
├── references.md             參考來源與查證狀態
├── figures/                  11 張完整圖表，各有 300 DPI PNG 與 SVG（Notebook 產生）
├── figures_slides/           7 張簡報專用精簡圖（300 DPI PNG＋SVG，尺寸配合投影片）
├── make_slides.py            產生正式簡報（python-pptx）；--export 以 PowerPoint 輸出 PDF 與預覽
├── make_slides_easy.py       產生易讀版簡報（進度報告用，正文 18 pt，細節在備忘稿）
├── make_slides_appendix.py   產生 2 頁研究附錄（特徵定義、統計方法、研究限制）
├── slide_export.py           以 PowerPoint 匯出 PDF／預覽的共用程式（用暫存檔，不影響已開啟的視窗）
├── presentation/             完整版 C_stylometric_analysis.pptx／.pdf、易讀版 *_easy.pptx／.pdf、QA 報告（逐頁預覽 PNG 不上傳，可由 PDF 轉出）
├── results/                  統計結果 CSV（見下表）
├── .gitignore                排除 .venv、nltk_data、逐篇特徵
├── .venv/                    本機虛擬環境（不需上傳）
└── nltk_data/                NLTK Punkt 英文切句模型（不需上傳）
```

## 重現步驟（macOS，CPU 即可）

```bash
cd FinalProject/C_stylometric_analysis
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
# 執行整份 Notebook（約 30 秒）；第一次會自動下載 Punkt 模型到 ./nltk_data
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
# 簡報專用圖（需先有 results/*.csv；約 10 秒）
.venv/bin/python make_slide_figures.py
# 正式簡報（需 python-pptx；--export 需 macOS 的 Microsoft PowerPoint 與 pymupdf）
.venv/bin/pip install python-pptx==1.0.2 pymupdf==2.2
.venv/bin/python make_slides.py --export
```

在 VS Code／Jupyter 互動執行時，kernel 請選擇 `.venv/bin/python`，並且**從本資料夾啟動**（Notebook 會檢查目前目錄是否為 `C_stylometric_analysis/`）。資料路徑固定為 `../name-that-llm/train.csv`。

已驗證環境：Python 3.12.13、numpy 2.5.5、pandas 3.1.1、matplotlib 3.11.2、seaborn 0.13.2、scikit-learn 1.9.1、scipy 1.18.1、nltk 3.10.4。中文字型使用 macOS 內建的 PingFang TC（拉丁字母使用 Arial）。在其他系統執行時，圖中的中文可能需要改字型。

## 輸出檔案

| 檔案 | 內容 |
|---|---|
| `results/model_feature_summary.csv` | **長表**：18 模型 × 81 特徵的篇數、平均、標準差、中位數、四分位數、非零文章比例、同題調整 z 分數 |
| `results/feature_correlation.csv` | 31 個主要數值特徵的 Spearman 相關矩陣 |
| `results/feature_importance_mi.csv` | MI（模型與提供者標籤）、隨機基準、折內 MI 範圍、η²、Kendall's W |
| `results/feature_prompt_controlled_tests.csv` | 149 組完整 Prompt 的 η² 拆解與 Friedman 檢定（BH 校正） |
| `results/feature_correlation_strong_pairs.csv` | \|ρ\| ≥ 0.7 的特徵對 |
| `results/model_profile_similarity.csv` | 模型兩兩之間的文體輪廓相關 |
| `results/markdown_typography_doc_share_by_model.csv` | 各模型含 Markdown／排版標記的文章比例 |
| `results/feature_quality_checks.csv` | 每個特徵的 NaN、inf、唯一值、非零比例、狀態（常數／稀少） |
| `results/feature_definitions.csv` | 特徵名稱、群組、定義 |
| `results/document_features.csv` | 每篇文章的特徵值（**不含原文**），供 D 在分組交叉驗證中使用；由競賽資料衍生，請勿公開上傳 |

| 完整圖（`figures/`） | 用途 | 簡報頁／簡報專用圖（`figures_slides/`） |
|---|---|---|
| `fig01_punctuation_rate_heatmap` | 14 種標點，每 100 詞頻率 | 備用 |
| `fig02_punctuation_glyph_choice` | 撇號、雙引號、em dash 的字形選擇 | 第 1 頁：`s1_unicode_glyph_choice` |
| `fig03_ttr_vs_mattr_length_effect` | TTR 的長度效應 vs MATTR | 第 2 頁：`s2_ttr_vs_mattr_length_effect` |
| `fig04_lexical_boxplots` | 詞彙多樣性箱型圖 | 備用 |
| `fig05_function_words_heatmap` | 功能詞同題調整 z 分數 | 備用 |
| `fig06_sentence_structure_boxplots` | 句型與句長箱型圖 | 備用 |
| `fig07_markdown_typography_heatmap` | Markdown 與排版標記比例 | 第 4 頁以文字補充 |
| `fig08_variance_decomposition_model_vs_prompt` | 模型／題目／殘差的變異拆解 | 第 3 頁：`s3_variance_decomposition_12features` |
| `fig09_model_feature_zscore_heatmap` | 模型 × 文體特徵熱力圖 | 第 4 頁：`s4_model_feature_zscore_12features` |
| `fig10_feature_spearman_correlation` | 特徵間相關熱力圖 | 第 5 頁：`s5_feature_correlation_15features`（附錄 `s5b_feature_correlation_all31`） |
| `fig11_mutual_information_ranking` | MI 排名與隨機基準 | 第 6 頁：`s6_mutual_information_top10` |

## 主要發現（詳見 `research_findings.md`）

1. **Em dash 與撇號的 Unicode 字形選擇是最強的文體線索**：Gemini 幾乎不用 em dash；Claude 與 GLM 從不使用 `’`；空白式 ` — ` 只出現在 4 個模型。
2. 控制題目後，**80 個特徵只有 5 個（都是 em dash 或撇號特徵）的模型效應大於題目效應**；句長、詞彙多樣性主要由題目決定。
3. **訓練資料沒有任何換行、段落或 Markdown**（只有 15 篇斜體），原定的段落與 Markdown 分析不可行，改用字形與排版特徵替代。
4. 文體特徵主要區分**提供者**：同提供者的輪廓平均較相似（0.547 vs −0.184），但 Anthropic 內部差異大；Claude 與 GLM、Gemini 3.7 與 3.8 的文體輪廓非常接近（r ≥ 0.94）。
5. MI 排名在依 `prompt_id` 分組的各訓練折中一致（ρ = 0.83–0.89；不等於測試集泛化能力），單一特徵最多只減少 11% 的標籤熵，需由 D 驗證組合後的分類效果。

## 與其他組員的分工界線

- 使用專題根目錄研究筆記（`../name-that-llm-research.md`）中的官方模型清單與 `prompt_id` 分組原則，沒有修改該檔案。
- 重新驗證 B 的基礎統計（全部一致），沒有重做 B 的圖表。
- 交給 D：候選特徵（`document_features.csv`、`feature_importance_mi.csv`）與三個待驗證假設。所有特徵篩選與 scaler 必須在交叉驗證的訓練折內 fit。
