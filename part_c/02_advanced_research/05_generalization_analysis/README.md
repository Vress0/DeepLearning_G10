# 05 泛化能力分析與跨版本比較

同一批待評分文章，V8 能參考完整題組時的平衡準確率為 64.08%，每題只保留五篇時降到 53.50%。這個[固定評分文章的對照](results/stress_summary.csv)顯示同題文章數會影響預測。Kaggle 隱藏測試集的同題密度仍未知。

[簡報用圖](figures/06_context.png) · [V9 同題密度分析](reports/V9.md) · [下一步｜Kaggle 提交](../06_kaggle_submission/README.md)

## 資料夾導覽

準備簡報時，先看 [reports/](reports/) 的研究結論、[figures/](figures/) 的圖和 [results/](results/) 的數據。重現實驗時，從 [scripts/](scripts/) 啟動流程，[analysis/](analysis/) 負責資料分析與繪圖，[evaluation/](evaluation/) 負責驗證和比較。執行紀錄在本機的 `logs/`，逐篇快取在 `private/`。

## 實驗與重現

**2026-12-15，台灣時間。** 本目錄延伸既有的 [02_advanced_research](../EXPERIMENTS.md)，不改寫 CP2、CP3 和 Kaggle 歷史版本。這輪只在 Mac 執行，沒有提交、上傳或付費運算。

- 先看 [繁中研究報告](reports/EXPERIMENT_REPORT.md) 與 [下一步](reports/NEXT_STEPS.md)。
- 本機可直接打開 [離線版](reports/G10_PartC.html)，或使用 [報告和簡報圖包](reports/G10_PartC.zip)。壓縮檔含 HTML 及十張圖的兩種格式。內嵌的研究表格為彙總值，沒有逐篇資料。這兩個生成檔不加入版本控制。
- 簡報可直接用 [學習曲線](figures/01_learning.png)、[變異分解](figures/05_effects.png)、[同文對照](figures/06_context.png)、[混淆矩陣](figures/07_confusion.png) 和 [V9 的同題密度實驗](figures/10_v9.png)。[全部十張](figures/) 均有 3840 × 2160、300 DPI 白底 PNG 和 SVG。
- [完整模型比較](results/models.csv) 提供五折、樣本 SD、pooled OOF BA、pooled Macro F1、時間和比較基準。[逐類結果](results/per_class.csv) 及 [29 組配對比較](results/paired.csv) 與該表共用模型代號。
- [防洩漏說明](reports/LEAKAGE_AUDIT.md) 區分逐篇、同批與外部資料三種條件。所有分數為本機研究紀錄，只有報告中特別標出 Public 的欄位來自 Kaggle。

## A、B 的資料回收

兩份結果已備份至本機的 `local/g10_A.csv` 和 `local/g10_B.csv`。從 `part_c/02_advanced_research` 執行下列指令可重現 [A、B 和合併對照](reports/NEXT_STEPS.md)。第一個程式比較 V5，第二個比較 V9 Word。

```sh
. ./shared/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python -B 02_qwen_features/evaluation/evaluate_team.py local/g10_A.csv local/g10_B.csv
../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python -B 05_generalization_analysis/evaluation/team_v9.py local/g10_A.csv local/g10_B.csv
```

## 重新執行

最新的 [V9 對照](reports/V9.md) 可在專案根目錄直接執行下列命令。第一行會重建兩份 Notebook，使用本機快取做完整對照及逐筆核對。後兩行可分別產生快速模擬的 Parquet，不會上傳。

```bash
./part_c/02_advanced_research/05_generalization_analysis/scripts/run_v9.sh
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v9word --fast --fold all
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v9 --fast --fold all
```

V9 的原始程式在 [v9.py](../03_clustering_matching/models/v9.py) 及 [build_v9.py](../06_kaggle_submission/builders/build_v9.py)。[v9_study.py](evaluation/v9_study.py) 產生各情境統計、[配對比較](results/v9_paired.csv)、私有的 `private/v9_oof.npz` 和 `private/v9_predictions.csv`。[verify_v9.py](evaluation/verify_v9.py) 核對 Notebook 後段與模擬器。[test_v9.py](../tests/test_v9.py) 包含固定批次、門檻、順序、去重、重排及輸出檢查。測試完成後，可單獨執行 [package_report.py](scripts/package_report.py) 更新離線包。

在專案根目錄執行下列命令。現有 macOS 環境已驗證。完整流程會寫入本目錄的 `results/`、`figures/` 與 `private/`。同一版本會重用訓練曲線和逐 token 快取，再執行統計、回放及測試。重跑後時間欄可能不同，研究報告是這次實驗的快照。

```bash
./part_c/02_advanced_research/05_generalization_analysis/scripts/run.sh
```

只做基礎學習曲線時執行 `./part_c/02_advanced_research/05_generalization_analysis/scripts/run_curves.sh`，無須載入 Qwen 權重。以下為單獨試跑或續算 token 特徵的方法。

```bash
cd part_c/02_advanced_research/05_generalization_analysis
export G10_PYTHON="$PWD/../../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python"
G10_LAB=$(cd .. && pwd)
. "$G10_LAB/shared/env.sh"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=0
"$G10_PYTHON" -B analysis/token_features.py --pilot
"$G10_PYTHON" -B analysis/token_features.py
```

`--pilot` 只讀或計算最短 64 篇以檢查執行，不作效果估計。完整執行每 64 篇以暫存檔原子寫入，可在同一台機器重啟。模型、程式、資料、精度或裝置指紋改變會重算。僅讀取本地權重，不會下載。MPS 優先，另支援 CUDA 和 CPU。CPU 路徑需要較長時間，本輪只實測 MPS。完整推論 164.1 秒，未執行 7B 第二次推論。

### 所需環境與本地檔案

- MacBook Pro，Apple M5，10 核心 CPU，24 GiB 統一記憶體，執行前磁碟可用約 571 GiB。沿用 Python 3.12 的 CP2 環境與 [原專案套件](../requirements.txt)，可用 `G10_PYTHON` 指定另一個相容直譯器。實際版本見 [audit.json](results/audit.json)。畫圖另需繁中字型，這台使用 PingFang TC。
- [來源檔與 SHA-256](results/source_checksums.csv) 列出訓練資料、題目分折、CP2 的文體與凍結向量、Qwen 兩份統計及 A/B/D 核對檔。[回放檔案清單](results/historical_checksums.csv) 含 S3、外部快取與歷史預測。還需要 CP3 內的類別順序、run_config、A 的歷史比較表，以及 `../local/v5model/` 的 Qwen2.5-1.5B 基礎模型和 tokenizer。離開本機的原始碼副本不含這些私有檔。
- 所有程式均在原專案路徑下讀取資源。若缺資料不會自動補抓。不要將訓練資料、逐篇特徵、權重或 OOF 隨程式發布。`private/` 已排除於 Git。

### 程式與輸出

| 程式 | 實作與查閱位置 |
|---|---|
| [inputs.py](analysis/inputs.py) | 比對 ID、文件、版本、類別與切分，重建 94／122 固定欄位 |
| [curves.py](analysis/curves.py) | 13 組曲線、診斷分折、等量設計與負對照，原始 [1,040 列](results/learning_runs.csv) |
| [token_features.py](analysis/token_features.py) | 37 項機率與序列特徵、[六項精度對照](results/token_precision.csv) |
| [distribution.py](analysis/distribution.py) | 12 項新增文體、[題目與模型效應](results/effects.csv)、[分折特徵](results/features_by_fold.csv)、[類別特徵](results/features_by_model.csv) |
| [extended.py](analysis/extended.py) | Rq、E14 兩條曲線、補充消融、[內層融合權重](results/nested_weights.csv) |
| [replay.py](evaluation/replay.py) | V8 核對、訓練折估 IDF、[80 批壓力測試](results/stress.csv) |
| [v8_check.py](evaluation/v8_check.py) | 舊版四種處理的[同批對照](results/v8_context_summary.csv)，另外核對[每批各題僅一篇時的誤分群比例](results/v8_singletons.csv)。需要原始外部快取與本輪 MPS 六項控制 |
| [evaluate_study.py](evaluation/evaluate_study.py) | [1,200 列完整曲線](results/all_learning_runs.csv)、[每折](results/curve_folds.csv)、[平均與 SD](results/curves_complete.csv)、[最後增幅](results/gains.csv)、[模型互補](results/diversity.csv)、[錯誤](results/error_summary.csv) |
| [audit.py](evaluation/audit.py) | 抽樣重建、[自由度修正](results/adjusted_effects.csv)、[額外隨機標籤](results/random_label_extra.csv) 與檔案核對 |
| [figures.py](analysis/figures.py)、[v9_plot.py](analysis/v9_plot.py) | 只使用彙總 CSV 產圖，標題數值對應這次資料版本 |
| [lora_v9.py](../04_lora_finetuning/evaluation/lora_v9.py) | 自本目錄執行 `"$G10_PYTHON" -B ../04_lora_finetuning/evaluation/lora_v9.py 0 1 2 3 4`，讀取 `../local/g10_v6_fold{0,1,2,3,4}.zip`、V5 和 V9 快取及 A/B 原版比較表，輸出[五折配對差](results/lora_v9_01234_paired.csv)與[情境平均](results/lora_v9_01234_cases.csv)。改傳 `2 3 4` 可重算[後三折](results/lora_v9_234_paired.csv) |
| [package_report.py](scripts/package_report.py) | 透過 markdown-it-py 4.3.0 與 beautifulsoup4 4.15.0 產生離線 HTML 和 ZIP，改動報告後可單獨重新執行 |
| [test_study.py](../tests/test_study.py) | 12 項單元與端到端測試，另有 [V9 專項測試](../tests/test_v9.py)。完整流程自動執行，缺少私有輸出時單跑 pytest 會略過整合測試 |

`private/predictions.csv` 為 2,699 列逐篇預測。`oof.npz`、`extended_oof.npz`、`replay_oof.npz` 皆位於 `private/`，以模型代號取出 N × 18 浮點陣列，`ids` 與 `labels` 記錄行列順序。部分歷史版本只保留標籤。`private/completeness.csv`、`prompt_accuracy.csv`、`high_confidence_errors.csv`、`splits.json` 分別供核對題組、逐題錯誤、高信心錯誤與抽樣。分數 CSV 使用 0 到 1，欄名帶 `_pp` 表百分點，`_pct` 表相對百分比，`_s` 表秒。

本機驗證流程直接執行 `./scripts/run.sh`，重跑整個實驗室測試可在 `part_c/02_advanced_research` 執行 `. ./shared/env.sh` 並以相同 Python 執行 `-m pytest -q -p no:cacheprovider`。不需啟動 Kaggle、Colab 或動用每日提交額度。
