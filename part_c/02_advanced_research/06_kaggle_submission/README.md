# 06 Kaggle 提交與本機模擬

[提交設定與私人權重說明](reports/V9_KAGGLE.md) · [歷史公開榜紀錄](../05_generalization_analysis/results/public_scores.csv) · [V9 回執](../05_generalization_analysis/results/v9_kaggle_receipts.csv)

| 版本 | Notebook |
|---|---|
| V2 至 V4 | [外部語料](notebooks/g10_external_soft.ipynb)、[校正](notebooks/g10_v3_calibrated.ipynb)、[相對文體](notebooks/g10_v4_relative.ipynb) |
| V5 | [Qwen 特徵](notebooks/g10_v5_qwen.ipynb) |
| V7、V8 | [雙分群](notebooks/g10_v7_consensus.ipynb)、[軟匹配](notebooks/g10_v8_matching.ipynb) |
| V9 | [字元交叉確認](notebooks/g10_v9_agreement.ipynb)、[Word](notebooks/g10_v9_word.ipynb)、[Word 加 LoRA](notebooks/g10_v9_word_lora.ipynb) |

Notebook 包含歷史候選和對照版本。提交狀態以回執為準。V6 的 [Colab 訓練檔](../04_lora_finetuning/notebooks/g10_v6_colab.ipynb)放在微調實驗中。

## 資料夾導覽

[notebooks/](notebooks/) 放各版提交檔，[builders/](builders/) 用來重建 Notebook。[scripts/](scripts/) 提供本機模擬工具，[reports/](reports/) 記錄提交設定。

從專案根目錄執行下列指令可用本機快取重播 V9 Word，不會連線提交。這項檢查需要第一部分的 S3 快取、外部語料與 Qwen 特徵。LoRA 融合版另見[五折評估](../04_lora_finetuning/README.md)。

```bash
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v9word --fast --fold all
```
