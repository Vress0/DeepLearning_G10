# A｜競賽研究與驗證策略

> 注意：本資料夾保留 Checkpoint 2 的歷史研究成果。
> Checkpoint 3 起，全組統一採用 Part D 的 StratifiedGroupKFold 固定折次。
> 最新驗證策略與實驗結果請參閱 [Checkpoint 3](../checkpoint3/README.md)。

Name That LLM · DeepLearning_G10 · Checkpoint 2

## 研究目標

競賽任務是根據文字內容辨識其來源 LLM（18 類別文字分類）。資料來源：[Kaggle — Name That LLM](https://www.kaggle.com/competitions/name-that-llm/overview)。本部分建立一致且可重現的驗證規範，供 B、C、D 組員後續分析與模型比較。

- 訓練資料共 2,699 筆、150 個 prompt、18 個模型類別。
- 欄位：`id`（樣本識別碼）、`prompt_id`（題目識別碼）、`text`（模型輸出）、`model`（分類標籤）。
- 主評估指標：Balanced Accuracy（各類別 Recall 的算術平均），輔助指標：Macro-F1。
- 主驗證：5-fold GroupKFold，按 `prompt_id` 分組，測試模型對未見過 prompt 的泛化能力。
- 對照驗證：5-fold StratifiedKFold（shuffle=True, random_state=42）。
- 兩者使用同一組 word/char TF-IDF + Logistic Regression 參數；每折獨立擬合 Pipeline，輸入僅為 `text`。

## 實際執行結果

| 驗證策略 | 平均 Balanced Accuracy | 標準差 | 平均 Macro-F1 | 每折重疊 prompt 數 |
|---|---:|---:|---:|---:|
| GroupKFold | 30.34% | 1.25 個百分點 | 28.82% | 0 |
| StratifiedKFold | 11.19% | 1.35 個百分點 | 10.66% | 147–149 |

GroupKFold 每折保留 30 個未見 prompt，兩種切分均涵蓋所有 18 個類別。本次對照中 GroupKFold 表現較高；因此不能假設隨機切分必然高估分數，也不能由一次實驗斷言造成差異的機制。選擇 GroupKFold 的主要理由是明確隔離 prompt、提升評估與未見題目泛化目標的一致性，而非取較高分數。這只是 A 部分的基準驗證，不代表 Kaggle leaderboard 成績或最終深度學習模型。

![兩種驗證策略比較](results/split_comparison.png)

![GroupKFold OOF 混淆矩陣](results/confusion_group.png)

## 組員使用方法

1. 由 Kaggle 取得原始 `train.csv`（本分支不重新散布原始競賽資料）。
2. 在 Google Colab 開啟 [Name_That_LLM_A_validation.ipynb](Name_That_LLM_A_validation.ipynb)。
3. 依序執行各儲存格並上傳 `train.csv`；不需 GPU。原執行環境 sklearn 1.6.1，其餘模型參數見 `results/settings.json`。
4. 後續模型請以 `id` 對應 `results/fold_assignments.csv`，使用 `GroupKFold_fold` 欄位作為固定的 1–5 折切分：每次保留指定折驗證，其他四折訓練。特徵工程、向量化與模型擬合均在訓練折內完成。
5. 不將 `id`、`prompt_id`、`model` 或 fold 欄位視為模型輸入；不要用驗證資料擬合前處理。
6. 報告五折 Balanced Accuracy 平均值及標準差，方便公平比較。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| Name_That_LLM_A_validation.ipynb | 可重跑的驗證 Notebook |
| results/settings.json | 固定參數與資料規模 |
| results/fold_assignments.csv | 每筆樣本的固定折分配 |
| results/split_checks.csv | 資料與 prompt 重疊檢查 |
| results/fold_scores.csv | 各折模型分數 |
| results/summary.csv | 兩種驗證方法的總結 |
| results/oof_predictions.csv | 每筆樣本各驗證策略的 out-of-fold 預測 |
| results/confusion_GroupKFold.csv、confusion_StratifiedKFold.csv | 混淆矩陣原始數值 |
| results/split_comparison.png、confusion_group.png | 實驗視覺化 |

原始實驗輸出保留不變。本分支僅負責 A 部分的驗證規範及對照實驗，不包含其他組員的 EDA、特徵工程或最終模型。
