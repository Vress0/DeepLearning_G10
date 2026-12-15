# 01 文體特徵萃取與模型融合

先看 [7 個核心程式](CP3/C_experiment_code/README.md)，再看[全組統一五折驗證](CP3/C_checkpoint3_unified_folds/README.md)。
在同一組驗證題目上，加入 122 項文體特徵後，TF-IDF 與凍結 RoBERTa 的五折平均平衡準確率分別增加 5.59 和 6.19 個百分點。

第一次重跑時，先依序執行 [CP1](CP1/C_stylometric_analysis/README.md)、[CP2 特徵工程](CP2/C_checkpoint2_feature_engineering/README.md) 和 [RoBERTa 融合](CP2/C_transformer_fusion/README.md) 的 Notebook，產生逐篇特徵與嵌入向量。CP3 和[進階研究](../02_advanced_research/README.md)會讀取這些檔案。

## 全部資料夾（依 Checkpoint 分組）

| CP | 資料夾 | 內容 |
|---|---|---|
| CP1 | [CP1/C_stylometric_analysis/](CP1/C_stylometric_analysis/README.md) | 94 個文體特徵、題目控制檢定 |
| CP2 | [CP2/C_checkpoint2_feature_engineering/](CP2/C_checkpoint2_feature_engineering/README.md) | 122 個特徵、消融實驗（E2 → E4 BA 32.63% → 37.49%） |
| CP2 | [CP2/C_integration_kit/](CP2/C_integration_kit/README.md) | `stylo_kit` 套件（fold 內標準化、FusionHead、評估）、洩漏稽核與測試 |
| CP2 | [CP2/C_transformer_fusion/](CP2/C_transformer_fusion/README.md) | 凍結 roberta-base 嵌入＋文體特徵（T0 → T1 +4.26 pp） |
| CP2 | [CP2/C_stacking_ensemble/](CP2/C_stacking_ensemble/README.md) | Soft Voting／Stacking 比較（S1–S5） |
| CP3 | [CP3/C_checkpoint3_unified_folds/](CP3/C_checkpoint3_unified_folds/README.md) | 在全組統一 fold 上重跑以上實驗；依事前規則提交 S3（BA 0.3852） |
| CP3 | [CP3/C_experiment_code/](CP3/C_experiment_code/README.md) | **核心程式導覽**：7 個檔案的閱讀順序與連結 |
| CP3 | [CP3/C_kaggle_submission/](CP3/C_kaggle_submission/README.md) | Kaggle 提交 notebook、離線資產與提交前檢查清單 |
| — | `../C_final_presentation/` | CP2、CP3 的 C 部分簡報與講稿 |

CP1、CP2 各資料夾保留當時的 GroupKFold 結果，供新舊 fold 對照。

## 沒有放進 repo 的檔案

- **比賽原始資料**（`train.csv`、`test.csv`）：請從 Kaggle 下載到 `part_c/name-that-llm/`，腳本以這個相對路徑讀取。
- **各資料夾 `.gitignore` 排除的逐篇衍生資料**（含 id、標籤的特徵、OOF 預測、嵌入向量）：重新執行各資料夾的 notebook 或腳本即可產生。
- **虛擬環境、NLTK 模型**：依各資料夾 README 與 `requirements.txt` 重建。
- **roberta-base 權重與 Kaggle Dataset 壓縮檔**（超過 GitHub 單檔上限）：權重是公開的 `FacebookAI/roberta-base`，可從 Hugging Face 下載後放回 `CP3/C_kaggle_submission/kaggle_dataset/c-s3-assets/roberta-base/`。
- `CP1/C_stylometric_analysis/analysis.ipynb` 中有一格輸出印出了訓練資料原文，上傳版本已清除該格輸出，程式碼不變。
