# C_checkpoint3_unified_folds — Part C 在全組統一 fold 上重跑

Checkpoint 3，C 部分（文體特徵）。全組決定 A、C、D 一律使用 **Part D 的 StratifiedGroupKFold 固定 fold**；
C 原本的 CP2 GroupKFold 與它幾乎無關（ARI ≈ 0），所以 CP2、Transformer fusion、Stacking 的分數全部在新 fold 上重算。

- **不修改舊資料夾**：本資料夾的 runner 以唯讀方式 import `C_checkpoint2_feature_engineering/`、`C_integration_kit/`、
  `C_transformer_fusion/`、`C_stacking_ensemble/` 的既有模組，只把外層 fold 換掉；舊結果全部保留，供新舊對照。
- **不重新切分**：外層 fold 來自 `fold_source/shared_prompt_folds.csv`（由
  `git show origin/part_a_checkpoint3:part_a/checkpoint3/results/shared_prompt_folds.csv` 取得，SHA-256 固定在 `cp3_common.py`）。
- **事前寫定提交規則**：`SUBMISSION_RULE.md` 在任何新分數產生前寫好；每個 runner 啟動時檢查它存在，並把 SHA-256 記進 `run_config.json`。

## 結果（統一 fold；BA 為 5 折平均 ± 樣本 SD，ddof=1）

| 實驗 | 舊 fold | 統一 fold | 差 |
|---|---|---|---|
| E1 Word TF-IDF | 0.2845 | 0.2819 ± 0.0132 | −0.26 pp |
| E2 Word + Char TF-IDF | 0.3263 | 0.3197 ± 0.0205 | −0.67 pp |
| E3 僅文體特徵 | 0.3301 | 0.3327 ± 0.0062 | +0.26 pp |
| E4 Word + Char + 文體（＝S1） | 0.3749 | 0.3756 ± 0.0206 | +0.07 pp |
| E5a MI 篩選 | 0.3712 | 0.3667 ± 0.0139 | −0.44 pp |
| E5b η² 篩選 | 0.3386 | 0.3238 ± 0.0209 | −1.48 pp |
| T0 凍結 RoBERTa | 0.3267 | 0.3237 ± 0.0128 | −0.30 pp |
| T1 RoBERTa + 文體 122（＝S2） | 0.3693 | 0.3856 ± 0.0150 | +1.63 pp |
| T2 RoBERTa + 文體 94 | 0.3697 | 0.3852 ± 0.0158 | +1.55 pp |
| S3 等權重 Soft Voting | 0.3863 | 0.3852 ± 0.0103 | −0.11 pp |
| S4 加權 Soft Voting | 0.3867 | 0.3915 ± 0.0090 | +0.49 pp |
| S5 Stacking（LR） | 0.3793 | 0.3827 ± 0.0160 | +0.34 pp |

- 仍為**可靠改善**：E2 → E4（+5.59 pp，CI [+3.63, +7.59]，5/5）、T0 → T1（+6.19 pp，CI [+4.30, +8.11]，5/5）、E2 → E5a、E1 → E2、E1 → E4；E4 → T0 仍為可靠變差。
- **不再可靠**：S1 → S3（+0.96 pp，CI [−0.07, +1.96]，4/5）、S1 → S4、S2 → S3、S2 → S4 都降為「無法判定」。
- 提交判定（`results/submission_decision.json`）：S3 OOF BA 0.3852 ≥ S1 0.3756 → **依規則提交 S3**；但 S1 → S3 只能寫「無法判定」。
- 再現性：S1 外層預測與統一 fold 的 E4 逐篇相同；S2 機率與統一 fold 的 T1 差異 0；標籤打亂後 T0／T1 BA 0.057／0.057（≈ 1/18）。
- 完整對照：`results/old_vs_new_scores.csv`、`results/old_vs_new_comparisons.csv`、`figures/fig01_old_vs_new_ba.png`。

## 外層 fold 的檢查（`cp3_common.load_unified_folds`）

每次執行都會確認：本機 fold 檔與 git 上的 Part A 版本逐位元相同；150 個 prompt 全部有 fold；每個 prompt 只在一折；
每折訓練／驗證 prompt 無交集、18 類都有；逐篇 fold 與 Part D `full_finetuning/fold_*/validation_predictions.csv` 完全相同。
fold 編號 0–4 對應 Part D 的資料夾 `fold_1`–`fold_5`。

## 與原版相同、沒有改動的設定

| 項目 | 設定 |
|---|---|
| 內層切分 | CP2 選 C：外層訓練集內 `GroupKFold(3)`；Fusion early stopping：外層訓練集內 `GroupKFold(5)` 第一折；Stacking 內層：外層訓練集內 `GroupKFold(5)`（兩個基底模型共用） |
| Stacking S1 的 C | 統一 fold 上 CP2 E4 以內層 CV 選出的各折 C（`results/cp2/fold_metrics.csv`） |
| 只在訓練折 fit | TF-IDF、去常數欄、MI／η² 篩選、StandardScaler、StyloFeaturizer、分類器、S4 權重、S5 meta-classifier |
| 超參數與種子 | 與 CP2／Fusion／Stacking 原版相同（SEED 42；分類頭 seed 0／1／2） |
| 重用的快取 | 凍結 roberta-base embedding（`C_transformer_fusion/embeddings/`，SHA-256 驗證）；文體特徵重新萃取並與 CP2 快取逐篇比對（最大差異 0） |

## 執行（從 repo 根目錄；CPU 即可）

首次執行請先依[核心研究說明](../../README.md)建立 CP2 特徵與 RoBERTa 快取。

```bash
export PYTHONDONTWRITEBYTECODE=1
part_c/01_stylometry_and_fusion/CP1/C_stylometric_analysis/.venv/bin/python part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_cp2.py        # E1–E5b
part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python   part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_fusion.py     # T0–T2
part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python   part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/run_stacking.py   # S1–S5
part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python   part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/decide_submission.py
part_c/01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python   part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/compare_old_new.py
```

順序不能換：Fusion 需要 CP2 的 E2／E4 參考結果，Stacking 需要 CP2 E4 選出的 C 與 Fusion T1 的機率（用來做再現性比對）。
`CP3_SMOKE_DIR=<資料夾>`（加上 CP2 的 `CP2_SMOKE=1`）是開發用流程測試，輸出到其他資料夾，正式結果沒有使用。

## 檔案

| 檔案 | 內容 |
|---|---|
| `SUBMISSION_RULE.md` | 事前寫定的提交規則與「可靠改善」用語規則 |
| `cp3_common.py` | 路徑、資料檢查、統一 fold 載入與檢查、判定規則 |
| `run_cp2.py`、`run_fusion.py`、`run_stacking.py` | 三階段 runner（呼叫既有模組） |
| `decide_submission.py` | 依規則機械式判定提交模型 → `results/submission_decision.json` |
| `compare_old_new.py` | 新舊 fold 對照 → `results/old_vs_new_*.csv`、`figures/fig01_old_vs_new_ba.png` |
| `fold_source/shared_prompt_folds.csv` | 外層 fold（150 個 prompt → fold 0–4；不含原文與標籤） |
| `results/cp2`、`results/fusion`、`results/stacking` | 各折分數、彙整、比較（含 bootstrap CI 與 verdict）、混淆矩陣、各類召回率、fold 檢查與洩漏檢查、`run_config.json` |
| `test/` | 重跑時產生的細節檔（各 seed 分數、S4 權重掃描等），程式不會讀取；不放進 repo（已列入 `.gitignore`） |
| `logs/` | 各 runner 的執行輸出 |
| `cache/` | 逐篇 fold、OOF 預測與機率（由競賽資料衍生，含 id 與標籤；已列入 `.gitignore`，**請勿上傳**） |
