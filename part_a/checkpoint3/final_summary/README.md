# Part A｜Checkpoint 3 最終驗證核對與模型結果彙整

**專題：** Name That LLM　｜　**負責人：** 陳柏諺（Part A）  
**彙整日期：** 2026-12-12　｜　**資料版本：** `main` 快照 `d7b8330a2c28eed89603ff825c93f9a39d2c5823`

## 1. 摘要

全組採用 Part D 原有的 StratifiedGroupKFold 固定外層五折驗證。A 已依共同折次重新執行基準模型，C 已重跑特徵工程、Transformer fusion 與 Stacking，D 保留原有實驗。共同表與 D Full Fine-tuning、LoRA final 的實際驗證折次完全一致；C 的執行紀錄亦通過逐篇一致性檢查。本次只核對與彙整既有成果，未新增模型訓練或實驗。

## 2. 統一驗證策略

- 資料：2,699 篇標註文章，150 個 `prompt_id`，18 種 LLM。
- 外層五折：Part D 的 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` 原始分配；實際使用固定 `prompt_id → fold` 對應表，而非重新呼叫 splitter。
- Fold ID 為 0–4；D 的資料夾 `fold_1`–`fold_5` 分別對應 0–4。
- 每次使用一折驗證、其餘四折訓練；同一 prompt 只能在同一折，避免同題資料跨訓練與驗證集合。
- CP2 原有 GroupKFold 與 StratifiedKFold 對照仍保留，不能用舊分折分數取代 CP3 統一分折結果。

### 2.1 每折資料分布

| Fold | 訓練文章 | 驗證文章 | 訓練 Prompt | 驗證 Prompt | Prompt 重疊 | 訓練／驗證類別 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,160 | 539 | 120 | 30 | 0 | 18／18 |
| 1 | 2,159 | 540 | 120 | 30 | 0 | 18／18 |
| 2 | 2,159 | 540 | 120 | 30 | 0 | 18／18 |
| 3 | 2,159 | 540 | 120 | 30 | 0 | 18／18 |
| 4 | 2,159 | 540 | 120 | 30 | 0 | 18／18 |

五折驗證文章合計 2,699 篇；每折訓練與驗證 Prompt 重疊數皆為 0。這確認了 Prompt 分組隔離，不代表所有可能的資料洩漏都已排除。

## 3. A/C/D 一致性核對

| 核對對象 | 證據方式 | 結果 |
|---|---|---|
| A 與 C 共用表 | 直接比對 Git blob | 150/150；通過 |
| 共同表與 D Full Fine-tuning | 直接逐篇比對 | 2699/2699；通過 |
| 共同表與 D LoRA final | 直接逐篇比對 | 2699/2699；通過 |
| D Full Fine-tuning 與 LoRA final | 直接逐篇比對 | 2699/2699；通過 |
| A CP2 與 D 資料身分 | 直接核對文章 ID、prompt、真實標籤 | 2699/2699；通過（不要求舊 fold 相同） |
| A CP3 實際使用折次 | 原始執行紀錄與程式 | 2699/2699（紀錄）；通過（依紀錄） |
| C CP2 特徵工程 | 執行紀錄、共同表、split_checks | 2699/2699（紀錄）；通過（依紀錄） |
| C Fusion | 執行紀錄、共同表 | 2699/2699（紀錄）；通過（依紀錄） |
| C Stacking | 執行紀錄、共同表 | 2699/2699（紀錄）；通過（依紀錄） |
| D Baseline / Frozen / Ensemble | 報告與分析程式 | 未獨立逐篇核對；依報告採用相同折次 |
| A/C 每折資料分布 | 直接核對 split_checks.csv | 5/5；通過 |

**核對結論：** 共同外層折次已統一；A/C 的共同表為相同 Git blob，D 的兩個實際逐折預測檔皆與其一致。C 三階段 `run_config.json` 均記錄 `identical_to_git_source=true`、`matches_partD_validation_predictions=true`、`n_docs=2699` 及 `smoke=false`。C 逐篇 cache 依專案規範未上傳，故本次未獨立重新核對 C 的實際逐篇預測；D baseline、Frozen、Ensemble 的折次依其報告及分析程式確認，未取得 baseline 逐篇分折檔進行獨立核對。上述兩類證據不應混稱為直接逐篇比對。

## 4. 統一模型評估口徑

Balanced Accuracy（BA）為 18 類 Recall 的等權平均；Macro-F1 為 18 類 F1 的等權平均。本表採五折各自計算後的平均值；BA 波動採五折樣本標準差（ddof=1），以百分點呈現。OOF 是合併各折驗證預測後重新計算的指標，與五折平均不同，不混列。CSV 原始數值以 0–1 比率儲存；以下展示至小數點後兩位。

## 5. 完整模型結果

### Part A

| 編號 | 模型 | BA 平均 | BA 樣本 SD（pp） | Macro-F1 平均 | 備註 |
|---|---|---:|---:|---:|---|
| A-CP3 | TF-IDF + Logistic Regression | 30.63% | 1.49 | 28.94% | 基準模型；Word/Char TF-IDF；固定 C=1 |

### Part C

| 編號 | 模型 | BA 平均 | BA 樣本 SD（pp） | Macro-F1 平均 | 備註 |
|---|---|---:|---:|---:|---|
| E1 | Word TF-IDF | 28.19% | 1.32 | 27.20% | 正式交叉驗證 |
| E2 | Word + Char TF-IDF | 31.97% | 2.05 | 30.95% | 正式交叉驗證 |
| E3 | 僅文體特徵 | 33.27% | 0.62 | 32.16% | 正式交叉驗證 |
| E4 | Word + Char TF-IDF + 文體 | 37.56% | 2.06 | 36.64% | 正式交叉驗證；與 S1 同一結果 |
| E5a | Word + Char + 文體（MI 篩選） | 36.67% | 1.39 | 35.27% | 正式交叉驗證 |
| E5b | Word + Char + 文體（η² 篩選） | 32.38% | 2.09 | 31.59% | 正式交叉驗證 |
| T0 | Frozen RoBERTa | 32.37% | 1.28 | 31.18% | 正式交叉驗證 |
| T1 | RoBERTa + 122 項文體特徵 | 38.56% | 1.50 | 37.53% | 正式交叉驗證；與 S2 同一結果 |
| T2 | RoBERTa + 94 項文體特徵 | 38.52% | 1.58 | 37.67% | 正式交叉驗證 |
| S3 | 等權重 Soft Voting | 38.52% | 1.03 | 37.39% | C 選定提交；依事前規則選定；與 S1 的改善無法判定 |
| S4 | 加權 Soft Voting | 39.15% | 0.90 | 38.01% | 正式交叉驗證；最高觀察 BA；未依提交規則選定 |
| S5 | Stacking（LR） | 38.27% | 1.60 | 36.80% | 正式交叉驗證 |

### Part D

| 編號 | 模型 | BA 平均 | BA 樣本 SD（pp） | Macro-F1 平均 | 備註 |
|---|---|---:|---:|---:|---|
| D1 | TF-IDF + Logistic Regression | 31.37% | 1.92 | 30.34% | 基準模型；與 A/C 的特徵設定不同 |
| D2 | Frozen DeBERTa + Logistic Regression | 37.15% | 1.40 | 36.86% | D 選定最終模型；Phase 4 全資料 fit 不另有獨立驗證分數 |
| D3 | DeBERTa Full Fine-tuning | 22.27% | 0.77 | 17.35% | 正式交叉驗證 |
| D4 | DeBERTa LoRA（Final） | 13.85% | 1.60 | 8.26% | 正式交叉驗證 |
| D5 | LoRA 初始診斷 | 5.74% | 0.41 | 0.73% | 診斷用途；非主要候選模型 |
| D6 | 等權重 Soft Voting | 38.60% | 0.67 | 38.07% | 正式交叉驗證 |
| D7 | Weighted Voting | 38.75% | 0.89 | 38.10% | 探索性；未使用完整 nested cross-fitting |
| D8 | Stacking | 38.15% | 1.17 | 37.25% | 探索性；未使用完整 nested cross-fitting |

共 21 項不同實驗設定／紀錄（含 1 項診斷及 2 項探索性結果）。C 的 S1=E4、S2=T1，已去除重複列。

## 6. 結果分析與研究限制

1. **基準模型：** A、C、D 的 TF-IDF 基準 BA 分別為 30.63%、31.97%、31.37%。共同折次使比較更一致，但特徵設定、超參數及環境不同，不應把差異歸因於單一變因。
2. **文體特徵：** C 的 E2→E4 在統一 fold 後由 31.97% 升至 37.56%（+5.59 pp）；T0→T1 由 32.37% 升至 38.56%（+6.19 pp）。C 自身報告將這兩個對照判定為可靠改善。
3. **深度學習：** D 的 Frozen DeBERTa + LR（37.15%）高於其 TF-IDF 基準（31.37%）；本次設定下 Full Fine-tuning 與 LoRA 較低，不能推論這兩種方法普遍較差。
4. **融合模型：** C 的 S4 加權 Soft Voting 取得最高觀察 BA（39.15%）。C 的 S3 等權重 Soft Voting 為 38.52%，D 的等權重 Soft Voting 為 38.60%。差距不能直接解讀為顯著優劣；D 的加權投票及 Stacking 缺少完整 nested cross-fitting，列為探索性。
5. **模型選擇：** C 依事前規則選擇 S3（OOF BA 38.52% ≥ S1 的 37.56%），但 S1→S3 的改善判定仍為「無法判定」。D 則選擇 Frozen DeBERTa + LR 進行 Phase 4 全資料 fit。這是各 Part 的選擇，並非本彙整另行決定全組最終提交模型。
6. **評估範圍：** 以上是標註訓練資料上的交叉驗證，並非 Kaggle 隱藏測試集成績；多個模型在相同驗證集進行選擇可能帶來選擇偏差。A CP2 與 CP3 的 scikit-learn 版本也不同，不可將其新舊分數差完全歸因於 Fold。

## 7. Part A 結論

本階段已完成共同固定折次的整理、既有核對證據的交叉驗證與統一口徑的模型結果彙整。統一外層 Fold 使全組能在相同驗證資料組合下呈現模型表現；比較結果屬觀察性，須保留上述核對與方法限制。

## 8. 可追溯資料來源

下列連結固定於本次彙整的 GitHub commit；此彙整不含競賽原文、逐篇預測或模型權重。

- [A CP3 研究說明](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_a/checkpoint3/README.md)
- [A 共同 Fold](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_a/checkpoint3/results/shared_prompt_folds.csv)
- [A 核對紀錄](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_a/checkpoint3/results/audit.json)
- [A 分折統計](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_a/checkpoint3/results/split_checks.csv)
- [A 模型結果](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_a/checkpoint3/results/summary.csv)
- [C CP3 研究說明](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/README.md)
- [C 共同 Fold](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/fold_source/shared_prompt_folds.csv)
- [C 共同 Fold 載入與逐篇核對程式](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/cp3_common.py)
- [C 分折統計](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/cp2/split_checks.csv)
- [C 特徵工程執行紀錄](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/cp2/run_config.json)
- [C Fusion 執行紀錄](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/fusion/run_config.json)
- [C Stacking 執行紀錄](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/stacking/run_config.json)
- [C 特徵工程分數](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/cp2/experiment_summary.csv)
- [C Fusion 分數](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/fusion/performance_summary.csv)
- [C Stacking 分數](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/stacking/performance_summary.csv)
- [C 提交決策](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/part_c/C_checkpoint3_unified_folds/results/submission_decision.json)
- [D Phase 3 研究報告](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/PHASE3_REPORT.md)
- [D 五折分數彙整](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/comparison/final/fold_metric_mean_std.csv)
- [D 各折原始分數](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/comparison/final/fold_comparison_all.csv)
- [D 分析程式](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/src/evaluation/phase3_analysis.py)
- [D Phase 4 模型選擇](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/README.md)
- D 實際逐折預測：[Full FT 1](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/full_finetuning/fold_1/validation_predictions.csv)、[Full FT 2](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/full_finetuning/fold_2/validation_predictions.csv)、[Full FT 3](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/full_finetuning/fold_3/validation_predictions.csv)、[Full FT 4](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/full_finetuning/fold_4/validation_predictions.csv)、[Full FT 5](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/full_finetuning/fold_5/validation_predictions.csv)
- D 實際逐折預測：[LoRA 1](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/lora_final/fold_1/validation_predictions.csv)、[LoRA 2](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/lora_final/fold_2/validation_predictions.csv)、[LoRA 3](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/lora_final/fold_3/validation_predictions.csv)、[LoRA 4](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/lora_final/fold_4/validation_predictions.csv)、[LoRA 5](https://github.com/Vress0/DeepLearning_G10/blob/d7b8330a2c28eed89603ff825c93f9a39d2c5823/partD/outputs/phase3/lora_final/fold_5/validation_predictions.csv)

## 9. 重現方式（程式碼）

從已包含 A、C、D 成果的 repo 根目錄執行。可使用 Python 3.10 以上，兩支程式均僅使用 Python 標準函式庫，不需安裝 pandas、scikit-learn 或下載模型。Windows 可使用 `python` 或 `py -3`。

```bash
python part_a/checkpoint3/final_summary/verify_folds.py --repo .
python part_a/checkpoint3/final_summary/aggregate_results.py --repo .
```

- `verify_folds.py`：讀取 A/C 共用表、D Full Fine-tuning 與 LoRA final 的 10 份逐折驗證檔、A CP2 ID/標籤、A/C split checks 及 A/C 執行紀錄；從 D 真實驗證資料重算分布，核對通過才輸出結果。Windows CRLF 會正規化為來源 Git blob 的 LF 再驗證 SHA-256。
- `aggregate_results.py`：讀取各模型原始五折分數，重新計算 BA 平均、樣本 SD、Macro-F1 平均；與既有 summary 比對（容許絕對誤差 1e-9），確認 C 的 E4/S1、T1/S2 逐折一致後去除重複，輸出 21 項模型及 105 筆折次分數。它不會訓練模型，也不從 OOF 指標取代五折平均。
- 可指定 `--out path/to/output` 將結果寫至其他資料夾；預設寫入本 `final_summary/`。如有缺檔、重複 ID、折次或分數不符，程式會以非零狀態停止；既有輸出可能仍存在，須以本次執行的 PASS 訊息為準。
- 兩支程式是 CP3 最終核對／彙整程式。若需要從原始 `train.csv` 重訓 A 的 TF-IDF + LR，另使用原有的 `part_a/checkpoint3/unified_validation.py`（需要 pandas、NumPy、scikit-learn 1.8.0，以及原始競賽訓練資料）。

本次測試以固定 GitHub 快照的實際欄位核對、逐折分數及本機重建的最小輸入鏡像執行兩支 Python 程式，並比對既有彙整的 63 個數值。並未在本機完整 clone 私有 repo 後直接執行，亦未重新訓練任何模型。詳細測試及證據邊界見 `TEST_REPORT.md`。

## 10. 檔案說明

| 檔案 | 用途 |
|---|---|
| `README.md` | 最終研究核對、完整分數及結論 |
| `verify_folds.py` | 固定折次、資料身分及執行紀錄核對 |
| `aggregate_results.py` | 五折平均及樣本 SD 自動重算、摘要核對 |
| `model_summary.csv` | 21 項實驗的統一指標與來源（0–1 比率） |
| `model_fold_scores.csv` | 21 項實驗 × 五折，共 105 筆分數 |
| `TEST_REPORT.md` | 程式測試方式、結果及限制 |
| `fold_audit.csv` | 一致性檢查、證據層級及限制 |
| `fold_distribution.csv` | 共同五折的資料分布 |

本彙整補充 A 原本 CP3 README／audit.json 的 `C 尚待確認` 歷史狀態，原始實驗檔不覆寫。
