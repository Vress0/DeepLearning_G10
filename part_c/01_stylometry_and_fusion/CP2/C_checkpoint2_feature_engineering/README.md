# C_checkpoint2_feature_engineering — Name That LLM：特徵工程與文體特徵驗證

Checkpoint 2，C 部分（沈品沅）。把 Checkpoint 1（`../../CP1/C_stylometric_analysis/`）的文體分析結果轉成分類特徵，並以 **prompt 分組的 5-Fold 交叉驗證**實際測試：文體特徵和 Word／Char TF-IDF 融合後，是否真的比較能辨識 18 種 LLM。

- **只處理 C 部分**：特徵萃取、特徵融合、消融實驗。沒有修改其他組員或 CP1 的任何檔案，也不涉及 Qwen3／LoRA 訓練。
- **資料安全**：原始 `train.csv` 唯讀（Notebook 開頭與結尾以 MD5 驗證一致）；原文只在本機處理，沒有送往任何外部服務。
- **所有數字都由 Notebook 實際執行產生**；12 個實驗（包含沒有改善的）全部列出。

## 主要結果（5-Fold GroupKFold，依 `prompt_id`；Balanced Accuracy 平均 ± 標準差）

| 實驗 | 特徵 | BA | 相對 E2（百分點） | 比 E2 好的折數 |
|---|---|---|---|---|
| E1 | Word TF-IDF | 0.2845 ± 0.0122 | −4.18 | 0/5 |
| **E2（Baseline）** | Word + Char TF-IDF | 0.3263 ± 0.0097 | — | — |
| E3 | 僅文體特徵（122 個） | 0.3301 ± 0.0094 | +0.37 | 3/5 |
| **E4** | Word + Char + 文體（全部） | **0.3749 ± 0.0118** | **+4.85** | **5/5** |
| E5a | Word + Char + 文體（折內 MI 篩選） | 0.3712 ± 0.0120 | +4.49 | 5/5 |
| E5b | Word + Char + 文體（折內 η² 篩選） | 0.3386 ± 0.0112 | +1.23 | 4/5 |

補充實驗（S1–S6：CP1 特徵子集、標點正規化、Linear SVM）與 7 個研究問題的完整分析見 `report_checkpoint2.md`。隨機猜測的 BA 為 1/18 = 0.056。

## 資料夾結構

```text
C_checkpoint2_feature_engineering/
├── README.md                              本檔
├── checkpoint2_feature_engineering.ipynb  主 Notebook（繁中說明，已執行，含全部輸出）
├── stylo_features.py                      可重複使用的文體特徵萃取模組（122 個特徵；含單元測試）
├── cp2_experiments.py                     切分、特徵融合、巢狀 CV、評估、bootstrap、置換重要性
├── cp2_plots.py                           圖表（300 DPI PNG）
├── report_checkpoint2.md                  繁體中文實驗結果分析報告（Q1–Q7）
├── slide_outline_checkpoint2.md           期末簡報 4 頁內容大綱（含講者備忘稿）
├── requirements.txt                       已驗證的套件版本
├── results/                               實驗結果 CSV／JSON（見下表）
├── figures/                               14 組實驗圖表（300 DPI PNG）
└── nltk_data/                             NLTK Punkt 英文切句模型（與 CP1 相同；不需上傳）
```

## 重現步驟（macOS，CPU 即可，不需要 GPU）

```bash
cd part_c/01_stylometry_and_fusion/CP2/C_checkpoint2_feature_engineering
# 可直接沿用 CP1 的虛擬環境（套件版本相同），或另建：
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# 模組自我測試（約 1 秒）
.venv/bin/python stylo_features.py
# 執行整份 Notebook（Apple M5 約 30 分鐘；主要時間在巢狀 CV、群組消融與權重敏感度）
.venv/bin/jupyter nbconvert --to notebook --execute --inplace checkpoint2_feature_engineering.ipynb --ExecutePreprocessor.timeout=7200
```

- 互動執行時請**從本資料夾啟動** kernel（Notebook 會檢查目前目錄）。資料路徑固定為 `../../../name-that-llm/train.csv`；CP1 比對用 `../../CP1/C_stylometric_analysis/results/document_features.csv` 與 `model_profile_similarity.csv`。
- 第一次執行若 `nltk_data/` 不存在，會自動下載 Punkt 模型（只下載模型，不上傳資料）。
- `CP2_SMOKE=1` 是開發用的快速檢查開關（縮小 C 網格、輸出到其他資料夾），**正式結果沒有使用**。
- 已驗證環境：Python 3.12.13、numpy 2.5.5、pandas 3.1.1、scipy 1.18.1、scikit-learn 1.9.1、joblib 1.6.0、matplotlib 3.11.2、nltk 3.10.4；Apple M5（10 核心）、macOS 27.2。完整超參數、隨機種子與環境記錄於 `results/run_config.json`。

## 實驗規範（防資料洩漏）

| 規範 | 作法 |
|---|---|
| 分組切分 | `GroupKFold(5, shuffle=True, random_state=42)`，依 `prompt_id`；所有實驗共用同一組 fold（`results/folds.csv`）；以 assert 確認訓練／驗證 prompt 無交集 |
| 只在訓練折 fit | TF-IDF 詞彙表與 IDF、移除常數欄、MI／η² 特徵篩選、StandardScaler、分類器 |
| 超參數 | `C` 由**巢狀內層** `GroupKFold(3)`（同樣依 `prompt_id`）在外層訓練集內選擇；外層驗證集只評分一次 |
| 不作為特徵 | `model`、`prompt_id`、`id`（prompt_id 只用於切分，以及 E5b 在訓練折內計算 η²） |
| 測試集 | 沒有使用測試集標籤；本階段不產生提交檔 |
| 文字前處理 | 不做 Unicode 正規化、不轉小寫原文、不移除標點（S2／S3 的正規化只用於 H1 消融） |
| 分類器 | 主要比較統一為 `LogisticRegression(lbfgs)`；Linear SVM 只作為補充（S4、S5） |

## 輸出檔案（`results/`）

| 檔案 | 內容 |
|---|---|
| `fold_metrics.csv` | 每個實驗 × 每折：選到的 C、內層 BA、BA、Macro F1、Accuracy、提供者層級 BA、特徵數、執行時間 |
| `per_fold_scores_vs_baseline.csv` | 各折 BA、平均、標準差、相對 E2 的百分點差異、比 E2 好的折數、Macro F1 |
| `experiment_summary.csv` | 每個實驗的彙整（含 OOF BA 與 prompt bootstrap 95% CI） |
| `improvement_comparisons.csv` | 13 組成對比較：各折差異、OOF 差異、bootstrap 95% CI、改善折數 |
| `fold_rank_consistency.csv` | 每折內的實驗排名（Kendall's W） |
| `confusion_matrix_<實驗>.csv` | 18 × 18 混淆矩陣（OOF） |
| `top_confusions.csv`、`provider_confusion_matrix_E4.csv` | 最常見的錯誤與提供者層級混淆 |
| `per_class_recall_main.csv` | 18 個模型在各主實驗的召回率 |
| `confusion_vs_cp1_similarity*.csv` | 153 個模型對的混淆率 vs. CP1 文體輪廓相關 |
| `stylo_importance_E3_coefficients.csv`、`stylo_coef_heatmap_top20_E3.csv`、`stylo_coefficients_E3_long.csv` | E3 標準化係數 |
| `stylo_group_permutation_importance.csv` | E3／E4 群組置換重要性 |
| `stylo_group_ablation_E3.csv` | E3 移除群組／只用群組 |
| `feature_selection_frequency.csv` | E5a／E5b 每個特徵被選入的折數 |
| `fusion_weight_sensitivity.csv` | 融合權重敏感度（事後分析） |
| `cost_benchmark.csv` | 特徵萃取、訓練、預測時間 |
| `feature_definitions_cp2.csv` | 122 個特徵的名稱、群組、來源（CP1／CP2 新增）、型態 |
| `run_config.json` | 超參數、隨機種子、執行環境、每個實驗的執行時間、MD5 |
| `document_features_cp2.csv`、`folds.csv`、`oof_predictions.csv` | 逐篇資料（含 id 與標籤，**不含原文**）；由競賽資料衍生，已列入 `.gitignore`，請勿公開上傳 |

## 圖表（`figures/`，300 DPI PNG）

| 圖 | 內容 | 簡報 |
|---|---|---|
| `fig01_ablation_main_experiments` | 6 個主實驗的 BA 與 Macro F1（平均 ± SD，點＝各折） | 第 3 頁 |
| `fig02_paired_fold_ba` | 同一折在不同實驗間的配對變化 | 第 3 頁備用 |
| `fig03_improvement_bootstrap_ci` | 13 組比較的改善幅度與 95% CI | 第 3 頁 |
| `fig04a/b/c_confusion_*` | E2、E3、E4 的 18 類混淆矩陣 | 備用 |
| `fig05_confusion_delta_E4_minus_E2` | 加入文體特徵後混淆矩陣的變化 | 備用 |
| `fig06_per_class_recall` | 18 個模型 × 主實驗的召回率 | 備用 |
| `fig07_provider_vs_model_ba` | 提供者層級 vs. 模型層級 BA | 第 4 頁備用 |
| `fig08_stylo_coef_importance_top25` | E3 係數重要性前 25 名 | 備用 |
| `fig09_stylo_coef_by_model_top20` | 特徵 × 模型 係數熱力圖 | 備用 |
| `fig10_stylo_group_importance` | 群組置換重要性與群組移除消融 | 第 1／4 頁 |
| `fig11_feature_selection_frequency` | E5a／E5b 折內篩選結果 | 備用 |
| `fig12_fusion_weight_sensitivity` | 融合權重敏感度 | 備用 |
| `fig13_supplementary_experiments` | 補充實驗（H1、CP1 子集、Linear SVM） | 備用 |
| `fig14_confusion_vs_cp1_profile_similarity` | CP1 文體相似度 vs. 混淆率 | 第 4 頁 |

## 與其他組員的分工界線

- 沿用 CP1（C 自己）的特徵定義與 `model_profile_similarity.csv`；沒有修改 CP1 資料夾。
- 給 D（模型）：`stylo_features.py` 可直接 `import`，對測試集只需要 `text`。建議的融合方式、權重與限制見報告第 6–7 節。
- 本資料夾的 Logistic Regression 只用來比較特徵組合，不是最終提交模型。
