# Kaggle 提交前檢查表與操作步驟（S3 等權重 Soft Voting）

> 本機檢查已全部完成（見下方 A）。B、C 需要在 Kaggle 網站上由組員本人操作；**提交只做一次，不依 Public Leaderboard 調整模型**。

## A. 本機已完成的檢查（2026-12-08）

| # | 項目 | 結果 | 證據 |
|---|---|---|---|
| A1 | 提交流程與已驗證實驗一致：以 CP2 的 5 折重跑提交流程，C 每折相同、S1 與 CP2 E4 逐篇相同、S1／S2／S3 機率差異 0、各折 S3 BA 相同（OOF 0.3863，CP2 舊 GroupKFold）。統一 fold 上的 S3 為 0.3852，見 `../../C_checkpoint3_unified_folds/` | ✔ | `results/pipeline_reproduction.json`、`verify_pipeline_reproduction.ipynb` |
| A2 | 訓練集 embedding 與 Transformer fusion 已存的逐位元相同（torch 預設 4 執行緒；改成 10 執行緒會有 ~7e-6 浮點差異，因此不設定執行緒數） | ✔ | 同上 |
| A3 | 離線：程式內封鎖所有非本機連線，流程中對外連線嘗試 0 次；`HF_HUB_OFFLINE`／`TRANSFORMERS_OFFLINE` | ✔ | `results/local_run_demo_test/run_log_s3.json` → `L5_network_attempts` |
| A4 | 權重來源：roberta-base（HF revision `e2da8e2f…`）6 個檔案的 SHA-256 與程式內固定值相符；`model.safetensors` 雜湊＝HF LFS 物件識別碼；載入後參數指紋與 CV 實驗相同；推論前後不變（未微調） | ✔ | 同上；`kaggle_dataset/c-s3-assets/MANIFEST.sha256` |
| A5 | 附加資料集完整性：22 個檔案逐一比對 SHA-256；沒有 MANIFEST 以外的檔案 | ✔ | Notebook 第 2 節 |
| A6 | 資料洩漏：所有 fit 只用 `train.csv`（L1）；把測試文章換掉後 S1 的 LR 係數完全相同（L2）；測試文章逐篇獨立，改變順序後機率差 ≤ 3e-7（L3）；特徵只來自 `text`（L4） | ✔ | `run_log_s3.json` → `checks` |
| A7 | 提交格式：真正的 Parquet（`PAR1`）；欄位恰為 `id`、`model`；筆數＝測試筆數；`id` 不重複且與測試集相同；無空值；標籤全在 18 個官方名稱內；欄位與 `sample_submission.parquet` 相同 | ✔ | `run_log_s3.json` → `format` |
| A8 | 執行時間：模擬 4,000 篇測試資料（由訓練文字抽樣、只用於計時），本機 CPU 全程 232 秒、峰值記憶體 2.7 GB；Kaggle 限制 9 小時 | ✔ | `results/timing_pseudo_test_4000_run_log.json` |
| A9 | 既有成果未被修改：CP1、CP2、Integration Kit、Transformer fusion、Stacking 與原始資料共 435 個檔案的 SHA-256 與執行前相同 | ✔ | — |

**本機無法確認的事項**：Kaggle 環境的套件版本（scikit-learn、transformers、pandas 可能與本機不同）。程式只使用穩定 API，Notebook 會印出版本；若版本不同，分數可能有極小的浮點差異，但不影響流程。這一點要靠 B3 的 Kaggle 互動執行確認。

## B. Kaggle 上的準備（需本人操作）

1. **建立私人 Dataset**：上傳 `kaggle_dataset/c-s3-assets/` 整個資料夾（約 480 MB），**設為 Private**。
   - 這個資料集只有程式碼與公開的 roberta-base 權重（MIT License），**不含任何競賽資料**。
   - 若使用 Kaggle CLI：先把 `dataset-metadata.json` 的 `YOUR_KAGGLE_USERNAME` 改成自己的帳號，再執行 `kaggle datasets create -p kaggle_dataset/c-s3-assets --dir-mode zip`。
   - 上傳後在 Dataset 頁面確認最上層是 `code/`、`roberta-base/`、`MANIFEST.sha256`（若多一層資料夾，Notebook 會因為 SHA-256 比對失敗而停止，不會產生錯誤的提交）。
2. **建立 Notebook**：在競賽頁面 *Code → New Notebook*，用 *File → Import Notebook* 匯入 `submission_s3_soft_voting.ipynb`。
3. **設定**：*Add Input* 加入競賽資料與上一步的 Dataset；*Settings* → **Internet：Off**、**Accelerator：None（CPU）**。
4. **互動執行一次**（Run All，測試集只有 3 列示範資料）：確認
   - 第 2 節 MANIFEST 全部相符、未列檔案為空
   - 第 8 節 `L1`、`L2` 為 true，`L5_network_attempts` = 0
   - 第 9 節格式檢查全部 true
   - 第 1 節印出的套件版本（記錄下來）
5. **Save Version → Save & Run All (Commit)**，等待完成。

## C. 正式提交（確認 B 全部無誤後才進行）

1. 在競賽頁面 *Submit Prediction* 選擇上述 Notebook 版本與 `submission.parquet`（或在 Notebook 的 Output 頁面按 *Submit*）。
2. Kaggle 會以約 4,000 篇隱藏測試資料重跑 Notebook；等待評分完成。
3. 把 Public Leaderboard 分數記錄到 `../../C_final_presentation/final_presentation_content.md` 第 12 頁。
4. **不要**根據 Public Leaderboard 修改模型、權重或閾值再重新提交；若要嘗試其他模型，需在 CV 上事前規劃並如實報告。

## D. 若 Kaggle 執行失敗

| 症狀 | 可能原因 | 處理 |
|---|---|---|
| 第 1 節找不到資料夾 | Dataset 未加入或路徑不同 | 確認 *Add Input*；程式會在 `/kaggle/input` 下自動搜尋 |
| 第 2 節 SHA-256 不符 | 上傳時資料夾結構改變或檔案損壞 | 重新上傳 `c-s3-assets`，保持原結構 |
| `LookupError: punkt_tab` | NLTK 路徑 | `s3_pipeline.py` 已把 `stylo_kit/nltk_data` 加入搜尋路徑；確認該資料夾有上傳 |
| `[offline guard] 已封鎖對外連線` | 某個套件嘗試連網 | 這正是要攔截的情況；回報錯誤訊息，不要關閉保護 |

## E. 修改附加資料集後重新產生 MANIFEST

```bash
cd kaggle_dataset/c-s3-assets
find . -type f ! -name MANIFEST.sha256 ! -name dataset-metadata.json ! -name '.DS_Store' | sed 's|^\./||' \
  | LC_ALL=C sort | while read f; do shasum -a 256 "$f"; done > MANIFEST.sha256
```
修改後須重新執行本機的兩個 Notebook（A1–A8）再上傳。
