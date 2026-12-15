# Part C｜Name That LLM

## 01 [文體特徵萃取與模型融合](01_stylometry_and_fusion/README.md)

換一道題目，還能從寫作風格辨識是哪個模型寫的嗎？CP1 到 CP3 依序探討文體特徵、TF-IDF、凍結 RoBERTa 與集成學習。全組共用的五折驗證按題目分組。

- [核心程式導覽](01_stylometry_and_fusion/CP3/C_experiment_code/README.md)
- [統一五折結果與重現步驟](01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/README.md)
- [S3 提交 Notebook 與離線資產](01_stylometry_and_fusion/CP3/C_kaggle_submission/README.md)

## 02 [進階模型研究與競賽優化](02_advanced_research/README.md)

同一批文章中有多少篇在回答相同的題目，會怎麼影響辨識結果？這部分沿用第一部分的 S3 預測，加入外部語料、Qwen、同題分群、軟匹配和 LoRA。閱讀結果時請分開比較逐篇分類、同批推論與 Kaggle 公開榜分數。

- [研究報告](02_advanced_research/05_generalization_analysis/reports/EXPERIMENT_REPORT.md)與[重現步驟](02_advanced_research/05_generalization_analysis/README.md)
- [V9 分群與同題密度實驗](02_advanced_research/05_generalization_analysis/reports/V9.md)
- [V9 Word 與 Qwen 7B LoRA 提交說明](02_advanced_research/06_kaggle_submission/reports/V9_KAGGLE.md)

## 共用資料與簡報

- 兩部分都從 `part_c/name-that-llm/` 讀取原始資料。請將 Kaggle 下載的 `train.csv`、`test.csv` 和 `sample_submission.parquet` 放在此處。
- [期末簡報與講稿](C_final_presentation/README.md)涵蓋兩部分。進階實驗的私人權重和逐篇預測分別保存在 `02_advanced_research/local/` 和 `02_advanced_research/05_generalization_analysis/private/`，由 Git 忽略。
