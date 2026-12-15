# Part C 進階研究與競賽優化

接續[文體特徵萃取與模型融合](../01_stylometry_and_fusion/README.md)，這部分從 S3 的預測出發，檢驗外部語料、Qwen 和同題文章能提供多少額外資訊。

## 期末報告順序

| 主題 | 可以問什麼？ | 建議展示 |
|---|---|---|
| [01 外部語料](01_external_data/README.md) | 多一批訓練文章有幫助嗎？ | [使用官方資料的對照](01_external_data/results/control.csv) |
| [02 Qwen 特徵](02_qwen_features/README.md) | Qwen 對下個詞的預測能幫忙辨識作者嗎？ | [V4 與 V5 比較](02_qwen_features/results/v5_comparison.csv) |
| [03 同題分群與匹配](03_clustering_matching/README.md) | 把相似回答放在一起判斷，分數會如何改變？ | [V5、V8、V9 五折結果](05_generalization_analysis/results/v9_models.csv) |
| [04 LoRA 微調](04_lora_finetuning/README.md) | Qwen 7B 能補回哪些錯誤？ | [五折改對與改錯篇數](05_generalization_analysis/results/lora_v9_01234_paired.csv) |
| [05 泛化能力](05_generalization_analysis/README.md) | 換一批文章後，分群還有用嗎？ | [同題文章密度實驗圖](05_generalization_analysis/figures/10_v9.png) |
| [06 Kaggle 提交](06_kaggle_submission/README.md) | 哪些版本有公開榜成績？ | [公開榜紀錄](05_generalization_analysis/results/public_scores.csv)與 [V9 提交回執](05_generalization_analysis/results/v9_kaggle_receipts.csv) |

[期末簡報與講稿](../C_final_presentation/README.md) · [完整研究報告](05_generalization_analysis/reports/EXPERIMENT_REPORT.md) · [各版實驗紀錄與重現指令](EXPERIMENTS.md) · [驗證限制](05_generalization_analysis/reports/LEAKAGE_AUDIT.md)

## 怎麼找檔案

每個主題都從 README 開始。準備報告時可先看 `results/` 的數據與 `reports/` 的紀錄。要看實作就開 `features/`、`models/` 或 `analysis/`，評估程式放在 `evaluation/`。需要執行時，從 `scripts/` 或 `notebooks/` 開始，重建 Notebook 的工具放在 `builders/`。各主題只保留有用到的資料夾。

## 執行與資料

以下指令從專案根目錄開始。先依[重現說明](EXPERIMENTS.md#重現)準備 Python 依賴。手動執行 Python 檔案前，從本目錄載入共用模組路徑。各個 shell 啟動檔會自行載入。

```bash
cd part_c/02_advanced_research
. ./shared/env.sh
python -m pytest -q tests
./06_kaggle_submission/scripts/simulate.sh --help
```

- [shared](shared/) 放置 S3 讀取、共用評估、團隊 Colab 工作包和環境設定。[tests](tests/) 收錄各主題的自動測試。
- 原始文章仍由 `../name-that-llm/` 讀取。權重和外部語料保留在 `local/`，逐篇分析快取保留在 `05_generalization_analysis/private/`。兩個本機目錄都由 Git 忽略。
- 早期版本的結果跟著各自主題存放。跨版本比較、五折融合結果和簡報圖表共用 [05 的表格](05_generalization_analysis/results/)與[圖庫](05_generalization_analysis/figures/)，以便追溯同一份數據。
