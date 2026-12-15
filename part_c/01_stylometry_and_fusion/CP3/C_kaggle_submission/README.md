# C_kaggle_submission — 最終提交：S3 等權重 Soft Voting

C 組（沈品沅）。本階段推薦模型 S3 ＝ 0.5 × S1（TF-IDF＋文體＋LR）＋ 0.5 × S2（凍結 RoBERTa＋文體＋融合分類頭）的 Kaggle 提交準備。**未進行端到端 fine-tuning。**

## 為什麼是 S3（保守解讀）

分數來自全組統一 fold（Part D 的 StratifiedGroupKFold(5)，依 prompt_id），詳見 [`../C_checkpoint3_unified_folds/`](../C_checkpoint3_unified_folds/)。

- **依事前寫定的提交規則**（[`SUBMISSION_RULE.md`](../C_checkpoint3_unified_folds/SUBMISSION_RULE.md)：S3 OOF BA ≥ S1 → 提交 S3）：S3 BA 0.3852 ± 0.0103 ≥ S1 0.3756 → 提交 S3。S3 **沒有任何需要調整的參數**。
- S4 加權 Soft Voting（0.3915）與 S2（0.3856）的 CV 分數略高於 S3，但規則在看到分數前就已固定，只比較 S3 與 S1，因此不改選。
- 相對 S1 +0.96 pp（95% CI [−0.07, +1.96]，4/5 折）→ **「無法判定」**（CI 下界未 > 0），不能寫成可靠改善。
- 事前宣告的主要假設（LR Stacking 勝過 S1）**未獲支持**（+0.71 pp，CI [−1.04, +2.41]，3/5 折）。
- 隱藏測試集上 S3 不一定勝過 S1；**只提交一次，不依 Public Leaderboard 調整。**

## 檔案

| 檔案 | 內容 |
|---|---|
| `submission_s3_soft_voting.ipynb` | **上傳到 Kaggle 的 Notebook**（未執行版本）：離線保護 → SHA-256 驗證 → 以完整 `train.csv` 訓練 S1、S2 → S3 → 洩漏與格式檢查 → `submission.parquet` |
| `kaggle_dataset/c-s3-assets/` | **上傳為 Kaggle 私人 Dataset**：程式碼（CP2 與 Integration Kit 逐字複製＋`s3_pipeline.py`）、NLTK punkt、roberta-base 權重、`MANIFEST.sha256`；不含競賽資料 |
| `verify_pipeline_reproduction.ipynb` | 本機驗證（已執行）：用提交流程重跑 CP2 的 5 折，與既有結果逐篇比對 |
| `SUBMISSION_CHECKLIST.md` | 本機檢查結果與 Kaggle 操作步驟 |
| `results/pipeline_reproduction.json`、`pipeline_reproduction_per_fold.csv` | 再現性比對結果 |
| `results/local_run_demo_test/` | 以本機 3 列示範 `test.csv` 執行的完整 Notebook、`run_log_s3.json`、`submission.parquet` |
| `results/timing_pseudo_test_4000_run_log.json` | 以 4,000 篇模擬測試資料（訓練文字抽樣，只用於計時）執行的紀錄 |

## 最終模型（在 Kaggle Notebook 內以完整訓練集重新訓練）

| 元件 | 設定（事前固定） | 完整訓練集上的結果 |
|---|---|---|
| S1 | Word 1–2 ＋ Char 1–5 TF-IDF ＋ 122 文體（1/√d）＋ LR；C 以 GroupKFold(3) 依 prompt 選擇（C_GRID 0.001–1000） | C = 10（內層 BA 0.3630）；179,859 維 |
| S2 | roberta-base（凍結、mean pooling、≤512 token）＋ 122 文體（StyloFeaturizer）＋ FusionHead；early stopping 集＝訓練集內 GroupKFold(5) 第一折；seed 0／1／2 平均 | best epoch 36／19／23 |
| S3 | 0.5 × S1 ＋ 0.5 × S2 → argmax | — |

## 本機驗證摘要

- **再現性**（CP2 舊 GroupKFold 上的驗證；此檢查證明提交流程與實驗程式碼逐篇相同，與使用哪一套 fold 無關）：提交流程在 CP2 的 5 折上 C 全部相同、S1 與 CP2 E4 逐篇相同、S1／S2／S3 機率最大差異 0、OOF BA S1 0.3749／S2 0.3693／S3 0.3863。
- **離線**：程式內封鎖對外連線，0 次嘗試。開發過程中這個保護攔到一個真實問題：CP2 的 `stylo_features.py` 在 import 時會切句，找不到 punkt 時會嘗試下載；已改為先指向附加資料集內的 punkt（下載到的模型與內附模型逐檔相同，因此先前結果不受影響）。
- **時間**：4,000 篇模擬測試資料，本機（Apple M5 CPU，torch 4 執行緒）全程 232 秒，峰值記憶體 2.7 GB。
- **既有成果**：435 個既有檔案 SHA-256 不變。

## 重現

```bash
cd part_c/01_stylometry_and_fusion/CP3/C_kaggle_submission
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1
# 本機模擬 Kaggle 執行（路徑以環境變數指定；在 Kaggle 上不需要）
NTL_COMP_DIR=../../../name-that-llm NTL_ASSET_DIR=kaggle_dataset/c-s3-assets NTL_OUT_DIR=results/local_run_demo_test \
  .venv/bin/jupyter nbconvert --to notebook --execute submission_s3_soft_voting.ipynb \
  --output-dir results/local_run_demo_test --output submission_s3_soft_voting_executed.ipynb
# 再現性驗證（需要 ../../CP2/ 下的特徵工程、Transformer fusion、Stacking 結果）
.venv/bin/jupyter nbconvert --to notebook --execute --inplace verify_pipeline_reproduction.ipynb
```

若修改 `kaggle_dataset/c-s3-assets/` 內任何檔案，需重新產生 `MANIFEST.sha256`（見 `SUBMISSION_CHECKLIST.md`）。
