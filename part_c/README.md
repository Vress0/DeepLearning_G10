# Part C｜文體特徵工程（Stylometry）

Name That LLM 期末專題的 C 部分。所有分數都是依 `prompt_id` 分組的 5 折交叉驗證，**不是 Kaggle 排行榜成績**。CP1、CP2、Fusion、Stacking 各資料夾保留當時的 GroupKFold 結果；Checkpoint 3 全組統一 fold（Part D 的 StratifiedGroupKFold）的結果在 `C_checkpoint3_unified_folds/`。

| 資料夾 | 內容 |
|---|---|
| `C_stylometric_analysis/` | Checkpoint 1：94 個文體特徵、題目控制檢定與簡報 |
| `C_checkpoint2_feature_engineering/` | Checkpoint 2：122 個特徵、12 個消融實驗（E2 → E4 BA 32.63% → 37.49%） |
| `C_integration_kit/` | 給組員串接用的 `stylo_kit` 套件、洩漏稽核與測試 |
| `C_transformer_fusion/` | 凍結 roberta-base 嵌入＋文體特徵融合（T0 → T1 +4.26 pp） |
| `C_stacking_ensemble/` | Stacking／Soft Voting 比較（S1–S5） |
| `C_checkpoint3_unified_folds/` | Checkpoint 3：在全組統一 fold 上重跑 CP2／Fusion／Stacking；依事前規則提交 S3（BA 0.3852） |
| `C_kaggle_submission/` | Kaggle 提交 notebook、離線資產與提交前檢查清單 |
| `C_final_presentation/` | Checkpoint 2 C 部分 4 頁簡報（.pptx／.pdf）與建置腳本 |

## 沒有放進 repo 的檔案

- **比賽原始資料**（`train.csv`、`test.csv`）：請從 Kaggle 下載到 `part_c/name-that-llm/`，腳本以這個相對路徑讀取。
- **各資料夾 `.gitignore` 排除的逐篇衍生資料**（含 id、標籤的特徵、OOF 預測、嵌入向量）：重新執行各資料夾的 notebook 或腳本即可產生。
- **虛擬環境、NLTK 模型**：依各資料夾 README 與 `requirements.txt` 重建。
- **roberta-base 權重與 Kaggle Dataset 壓縮檔**（超過 GitHub 單檔上限）：權重是公開的 `FacebookAI/roberta-base`，可從 Hugging Face 下載後放回 `C_kaggle_submission/kaggle_dataset/c-s3-assets/roberta-base/`。
- `C_stylometric_analysis/analysis.ipynb` 中有一格輸出印出了訓練資料原文，上傳版本已清除該格輸出，程式碼不變。
