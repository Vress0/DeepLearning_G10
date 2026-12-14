# Part C｜文體特徵工程（Stylometry）

Name That LLM 期末專題的 C 部分。所有分數都是依 `prompt_id` 分組的 5 折交叉驗證，**不是 Kaggle 排行榜成績**。CP1、CP2、Fusion、Stacking 各資料夾保留當時的 GroupKFold 結果；Checkpoint 3 全組統一 fold（Part D 的 StratifiedGroupKFold）的結果在 `C_checkpoint3_unified_folds/`。

## 從這裡開始看

CP3 的結果靠 7 個核心程式就能說明，導覽在 [`CP3/C_experiment_code/`](CP3/C_experiment_code/README.md)：

1. [`cp3_common.py`](C_checkpoint3_unified_folds/cp3_common.py)：統一 fold 與防洩漏檢查
2. [`stylo_features.py`](CP2/C_checkpoint2_feature_engineering/stylo_features.py)：122 個文體特徵
3. [`run_cp2.py`](C_checkpoint3_unified_folds/run_cp2.py)＋4. [`cp2_experiments.py`](CP2/C_checkpoint2_feature_engineering/cp2_experiments.py)：TF-IDF 路線（E2 → E4，+5.6 pp）
5. [`run_fusion.py`](C_checkpoint3_unified_folds/run_fusion.py)＋6. [`torch_fusion.py`](CP2/C_integration_kit/stylo_kit/torch_fusion.py)：RoBERTa 路線（T0 → T1，+6.2 pp）
7. [`decide_submission.py`](C_checkpoint3_unified_folds/decide_submission.py)：依事前規則提交 S3

## 全部資料夾（依 Checkpoint 分組）

| CP | 資料夾 | 內容 |
|---|---|---|
| CP1 | `CP1/C_stylometric_analysis/` | 94 個文體特徵、題目控制檢定 |
| CP2 | `CP2/C_checkpoint2_feature_engineering/` | 122 個特徵、消融實驗（E2 → E4 BA 32.63% → 37.49%） |
| CP2 | `CP2/C_integration_kit/` | `stylo_kit` 套件（fold 內標準化、FusionHead、評估）、洩漏稽核與測試 |
| CP2 | `CP2/C_transformer_fusion/` | 凍結 roberta-base 嵌入＋文體特徵（T0 → T1 +4.26 pp） |
| CP2 | `CP2/C_stacking_ensemble/` | Soft Voting／Stacking 比較（S1–S5） |
| CP3 | `C_checkpoint3_unified_folds/` | 在全組統一 fold 上重跑以上實驗；依事前規則提交 S3（BA 0.3852）。組員的彙整程式會讀這個路徑，所以留在 `part_c/` 底下 |
| CP3 | `CP3/C_experiment_code/` | **核心程式導覽**：7 個檔案的閱讀順序與連結 |
| CP3 | `CP3/C_kaggle_submission/` | Kaggle 提交 notebook、離線資產與提交前檢查清單 |
| — | `C_final_presentation/` | CP2、CP3 的 C 部分簡報與講稿 |

CP1、CP2 各資料夾保留當時的 GroupKFold 結果，供新舊 fold 對照。

## 沒有放進 repo 的檔案

- **比賽原始資料**（`train.csv`、`test.csv`）：請從 Kaggle 下載到 `part_c/name-that-llm/`，腳本以這個相對路徑讀取。
- **各資料夾 `.gitignore` 排除的逐篇衍生資料**（含 id、標籤的特徵、OOF 預測、嵌入向量）：重新執行各資料夾的 notebook 或腳本即可產生。
- **虛擬環境、NLTK 模型**：依各資料夾 README 與 `requirements.txt` 重建。
- **roberta-base 權重與 Kaggle Dataset 壓縮檔**（超過 GitHub 單檔上限）：權重是公開的 `FacebookAI/roberta-base`，可從 Hugging Face 下載後放回 `CP3/C_kaggle_submission/kaggle_dataset/c-s3-assets/roberta-base/`。
- `CP1/C_stylometric_analysis/analysis.ipynb` 中有一格輸出印出了訓練資料原文，上傳版本已清除該格輸出，程式碼不變。
