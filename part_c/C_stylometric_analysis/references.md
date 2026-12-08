# 參考資料（C 部分：特徵工程與文體分析）

查證日期：2026-11-28（Asia/Taipei）。

**查證狀態說明**
- ✅ **已查證**：本次實際讀取頁面內容，確認標題、作者與相關內容。
- 🔶 **部分查證**：頁面無法直接讀取，但已透過可信的第二來源或本機套件文件確認書目資訊。
- ⚠️ **未能查證**：本次無法讀取內容，不作為任何結論的依據。

本研究所有數字都由 `analysis.ipynb` 在本機計算。以下公開 Notebook 與 repo 只用於**方法參考**與**結果交叉比對**，沒有直接複製任何程式碼或數字。

---

## 1. Kaggle 官方資料

| 來源 | 網址 | 參考內容 | 與本研究的關係 | 狀態 |
|---|---|---|---|---|
| Kaggle — Name That LLM（Data 頁） | https://www.kaggle.com/competitions/name-that-llm/data | 資料欄位；訓練集 2,699 篇、150 組 Prompt；資料只經過「輕微格式清理」（例如移除包覆整篇的粗體） | 第 9 節解讀 Markdown 分析的前提 | ⚠️ 頁面以 JavaScript 渲染，自動工具只讀到標題。格式清理的描述取自任務說明與專題根目錄的 `name-that-llm-research.md`（該筆記於 2026-11-25 引用此頁）。欄位與筆數已由本 Notebook 第 2 節用實際檔案驗證。 |
| Kaggle — Name That LLM（Overview） | https://www.kaggle.com/competitions/name-that-llm/overview | 評估指標 Balanced Accuracy、18 個模型名稱、測試集使用未出現過的 Prompt | 決定提供者分組（第 4.2 節）與 `prompt_id` 分組切分（第 12 節） | ⚠️ 同上，內容取自 `name-that-llm-research.md` |

## 2. 本競賽參賽者的公開 Notebook／Repo

| 來源 | 網址 | 參考內容 | 與本研究的關係 | 狀態 |
|---|---|---|---|---|
| alvinnnnnnnnnn, *Name-That-LLM*（GitHub，含 `eda.ipynb`） | https://github.com/alvinnnnnnnnnn/Name-That-LLM | 每 100 詞標點頻率 EDA。回報 Claude 與 GLM 不使用彎撇號 `’`、Gemini 與 Qwen 幾乎不用 em dash、空白 em dash 只出現在 Opus 4.6、Opus 5 與 GLM、Gemini 冒號最少（0.16–0.18）、各模型平均句長 20.7–26.9 詞、`claude-opus-5` 句長變異最大；並使用 5-fold GroupKFold（依 `prompt_id`） | **交叉比對**：本研究第 6、8 節在本機獨立重算後，得到方向一致的結果（例如冒號 0.16–0.18、空白 em dash 只出現在同樣 4 個模型）。平均句長範圍略有不同（本研究 20.3–27.4），推測與切句方法不同有關（未驗證）。 | ✅ |
| jerrythomas, *name-that-llm*（GitHub） | https://github.com/jerrythomas/name-that-llm | 文體 facet 框架（標點、功能詞、Prompt 置中）；指出「passages contain no markdown or emoji」；回報 grouped CV 遠比 random split 更合理 | **交叉比對**：與本研究第 3、9 節「資料沒有 Markdown 與換行」的觀察一致。其「Prompt 置中（prompt centring）」概念與本研究第 10 節的同題調整 z 分數相似。 | ✅ |
| Ryqn0, *name-that-llm* PR #3「feat(eda): EDA notebook…」 | https://github.com/Ryqn0/name-that-llm/pull/3 | EDA 規劃（標點 z 分數、風格分群）；回報「GLM writes like Claude (style clusters, ARI 0.49)」與「gemini-3.7 vs 3.8 is near-indistinguishable (0.56)」 | **交叉比對**：本研究第 10.1 節的模型輪廓相似度，獨立得到 `claude-fable-5`–`glm-5.3` r = 0.950、`gemini-3.7`–`gemini-3.8` r = 0.939，方向一致。PR 中提到的 Kaggle Notebook（ryqn00/name-that-llm-eda）本次**未讀取**。 | ✅（只有 PR 說明） |
| dustinober1, *Name_That_LLM*（GitHub） | https://github.com/dustinober1/Name_That_LLM | 54 個文體特徵加 SVD 的 GBDT；README 主張 Markdown 排版（lists, headers, tables）是跨題目穩定的訊號 | **反例**：本研究第 9 節的實際資料顯示訓練集中沒有條列、標題或表格，該主張不適用於本資料。這說明不能直接套用他人假設，必須用資料驗證。 | ✅ |
| ZQ051031, *kaggle-name-that-llm*（GitHub） | https://github.com/ZQ051031/kaggle-name-that-llm | 約 70 個手工特徵的設計清單（em/en dash、彎直引號、TTR、句長 std、功能詞）；作者明言只用**合成資料**驗證 | 只作為特徵設計清單的對照；其分數不能代表真實資料表現，本研究不引用其數字 | ✅ |
| Noussair Mighri, Kaggle Discussion #751802 | https://www.kaggle.com/competitions/name-that-llm/discussion/751802 | （專題根目錄研究筆記引用此討論，內容為群組指派方法） | 與 C 部分無直接關係，不作為依據 | ⚠️ 本次只讀到頁面標題 |

## 3. 方法與工具的官方文件

| 來源 | 網址 | 參考內容 | 用於 | 狀態 |
|---|---|---|---|---|
| scikit-learn — `mutual_info_classif` | https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html | 以 kNN 距離做熵估計（Kraskov 2004；Ross 2014）；`discrete_features`；`n_neighbors=3`；`random_state` 控制加入連續特徵的微小雜訊；單位為 nats | 第 12 節 MI | ✅（頁面為 1.9.1 版，與本機版本相同） |
| scikit-learn — `StratifiedGroupKFold` | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html | 群組不重疊、盡量分層的 K-fold | 第 12 節折內 MI 穩定度（示範防洩漏） | ✅ |
| SciPy — `spearmanr` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html | Spearman 等級相關 | 第 7、11 節 | ✅ |
| SciPy — `friedmanchisquare` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html | 重複量測（區組）的 Friedman 檢定 | 第 10 節 | 🔶 以本機 scipy 1.18.1 docstring 確認 API 與參考文獻（Demšar, 2006） |
| SciPy — `false_discovery_control` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html | Benjamini–Hochberg FDR 校正 | 第 10 節 | 🔶 以本機 docstring 確認，引用 Benjamini & Hochberg (1995) |
| SciPy — `kruskal` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html | 獨立樣本 Kruskal–Wallis 檢定 | **未採用**。同題資料是區組設計而非獨立樣本，因此改用 Friedman（第 10 節說明） | ✅ |
| NLTK — Punkt sentence tokenizer | https://www.nltk.org/api/nltk.tokenize.punkt.html | 非監督學習縮寫、搭配詞與句首詞的句子切分器 | 第 8 節切句 | ✅ |

## 4. 學術文獻

| 文獻 | 識別碼／網址 | 用於 | 狀態 |
|---|---|---|---|
| Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type–token ratio (MATTR). *Journal of Quantitative Linguistics*, 17(2), 94–100. | https://doi.org/10.1080/09296171003643098 | 第 7 節 MATTR 定義 | 🔶 出版社頁面回傳 403；書目資訊經 koRpus R 套件文件（https://search.r-project.org/CRAN/refmans/koRpus/html/MATTR.html）與 Thieme 期刊參考文獻列表交叉確認。**本研究未讀到原文**，視窗大小 50 是本研究自訂（理由見 Notebook 第 7 節），不宣稱這是原文的建議值。 |
| Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E*, 69, 066138. | https://doi.org/10.1103/PhysRevE.69.066138 | 第 12 節 MI 估計原理 | ✅ |
| Ross, B. C. (2014). Mutual information between discrete and continuous data sets. *PLOS ONE*, 9(2), e87357. | https://doi.org/10.1371/journal.pone.0087357 | 第 12 節（連續特徵 × 類別標籤的 MI） | ✅ |
| Kiss, T., & Strunk, J. (2006). Unsupervised multilingual sentence boundary detection. *Computational Linguistics*, 32, 485–525. | （書目取自 NLTK 官方文件） | 第 8 節 Punkt | 🔶 經 NLTK 文件確認書目，未讀原文 |
| Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *JRSS-B*, 57(1), 289–300. | （書目取自 SciPy docstring） | 第 10 節多重比較校正 | 🔶 |
| Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30. | （書目取自 SciPy docstring） | 第 10 節 Friedman 檢定背景 | 🔶 |
| Freeburg, E. M. (2026). *The Last Fingerprint: How Markdown Training Shapes LLM Prose*. arXiv:2603.27006. | https://arxiv.org/abs/2603.27006 | 背景：該文主張 em dash 是 Markdown 結構在散文中的殘留；要求模型不要用 Markdown 時，em dash 仍然保留 | 背景參考，用於第 6 節「字形選擇可能來自訓練程序」的**推論**；本研究沒有驗證此因果 | ✅（摘要頁） |

## 5. 未採用或未能查證的來源

- Stamatatos, E. (2009). A survey of modern authorship attribution methods. *JASIST*（https://doi.org/10.1002/asi.21001）：出版社頁面回傳 403，本次無法查證，**不作為任何結論的依據**。
- Kendall's W 公式（$W=\chi^2_F/(n(k-1))$）是標準統計定義，本次沒有另外查證原始文獻。
