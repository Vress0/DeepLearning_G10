# Part A｜競賽研究與驗證策略

## 1. 研究目標

本部分負責 Name That LLM 競賽的研究分析、評估指標、驗證策略設計及全組模型實驗結果彙整。

主要研究內容包括：

- 競賽背景與資料集分析
- Balanced Accuracy 與 Macro-F1 評估指標
- KFold、StratifiedKFold、GroupKFold 驗證策略
- Prompt 資料洩漏防範
- TF-IDF + Logistic Regression 基準模型建立
- 全組 StratifiedGroupKFold 固定折次統一
- A、C、D 模型驗證一致性核對
- 全組實驗結果比較與彙整

## 2. 專案結構

| 資料夾 | 內容 |
|---|---|
| [checkpoint2](./checkpoint2/) | 驗證策略研究與基準模型實驗 |
| [checkpoint3](./checkpoint3/) | 統一 Fold 後的基準模型重新驗證 |
| [final_summary](./checkpoint3/final_summary/) | 全組 Fold 核對、實驗結果彙整與程式碼 |
| [presentation](./checkpoint3/presentation/) | Checkpoint 3 簡報 |

## 3. 主要程式碼

| 程式 | 功能 |
|---|---|
| [Name_That_LLM_A_validation.ipynb](./checkpoint2/Name_That_LLM_A_validation.ipynb) | 驗證策略比較與基準模型實驗 |
| [unified_validation.py](./checkpoint3/unified_validation.py) | 使用共同固定 Fold 重新訓練及評估基準模型 |
| [verify_folds.py](./checkpoint3/final_summary/verify_folds.py) | 核對全組 Fold 與資料一致性 |
| [aggregate_results.py](./checkpoint3/final_summary/aggregate_results.py) | 自動彙整全組模型評估結果 |

## 4. 最終驗證策略

全組統一採用 Part D 的 StratifiedGroupKFold 固定五折分配，以 prompt_id 作為分組依據，避免相同 Prompt 同時出現在訓練集與驗證集。

| 項目 | 數值 |
|---|---:|
| 資料總數 | 2,699 |
| LLM 類別 | 18 |
| Prompt 數量 | 150 |
| Fold 數量 | 5 |
| 每折驗證 Prompt 數量 | 30 |
| 訓練與驗證 Prompt 重疊 | 0 |

## 5. 主要研究成果

| 項目 | 結果 |
|---|---:|
| A 基準模型 Balanced Accuracy | 30.63% |
| A 基準模型 Macro-F1 | 28.94% |
| A 基準模型 BA 樣本標準差 | 1.49 百分點 |
| 全組共同 Fold 核對 | 通過 |
| 全組彙整實驗數量 | 21 |
| 全組最高觀察 Balanced Accuracy | 39.15% |

所有模型比較數據均為交叉驗證結果，並非 Kaggle 正式成績。最高觀察分數亦不代表具有統計上的顯著優勢。

## 6. 詳細研究文件

- [Checkpoint 2 研究報告](./checkpoint2/README.md)
- [Checkpoint 3 研究報告](./checkpoint3/README.md)
- [全組最終驗證與實驗彙整報告](./checkpoint3/final_summary/README.md)
- [全組模型比較結果](./checkpoint3/final_summary/model_summary.csv)
- [Fold 一致性核對結果](./checkpoint3/final_summary/fold_audit.csv)
- [程式測試報告](./checkpoint3/final_summary/TEST_REPORT.md)

詳細實驗方法、執行方式、驗證證據及研究限制請參閱各階段的 README。

## 7. 研究負責人

- 姓名：陳柏諺
- 學號：B1328043
- 組別：Group 10
- 分工：Part A — Competition Research and Validation Strategy