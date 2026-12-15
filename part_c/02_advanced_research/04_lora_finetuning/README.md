# 04 Qwen 7B LoRA 微調與融合

先用 [V6 訓練程式](models/v6_lora.py)微調 Qwen 7B，再將它的逐篇分類機率與 V9 Word 融合。V9 Word 占 80%，LoRA 占 20%。

| 階段 | 使用檔案 |
|---|---|
| 訓練 | [Colab Notebook](notebooks/g10_v6_colab.ipynb)、[團隊分折 Notebook](../shared/team_colab/) |
| 核對 | [單折結果](evaluation/evaluate_v6.py)、[V9 融合比較](evaluation/evaluate_v9_lora.py) |
| 彙整 | [五折分析](evaluation/lora_v9.py)、[各折與合併結果](../05_generalization_analysis/results/lora_v9_01234_paired.csv) |
| 推論 | [載入五組權重](models/v9_lora_inference.py)、[Kaggle 融合版](../06_kaggle_submission/notebooks/g10_v9_word_lora.ipynb) |

本機完整題組的合併折外平衡準確率從 63.01% 升至 63.75%。共改對 78 篇、改錯 58 篇。增幅的 95% 配對區間包含零。此處每篇文章只用沒看過該題的那一折 LoRA 評分。

## 資料夾導覽

介紹時可依上表說明訓練與融合，再看[五折結果](../05_generalization_analysis/results/lora_v9_01234_paired.csv)。本目錄的 [results/](results/) 只收錄 V6 第 0 折的比較。

[models/](models/) 放訓練與推論程式，[evaluation/](evaluation/) 放評估程式。要在 Colab 執行，直接開 [notebooks/](notebooks/)。修改程式後如需重建 Notebook，再用 [builders/](builders/)。Mac 上核對下載檔的工具在 [scripts/](scripts/)。

[下一步：泛化能力分析](../05_generalization_analysis/README.md)
