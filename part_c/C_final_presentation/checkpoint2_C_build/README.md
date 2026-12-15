# Checkpoint 2｜C 部分簡報（4 頁正文）建置檔

輸出：`../C_checkpoint2_feature_engineering_slides.pptx`（可編輯）；PDF 在同一層。

| 頁 | 標題（研究重點） | 圖 |
|---|---|---|
| C-1 | 把 LLM 的寫作習慣變成 122 個文體特徵 | `p1_feature_groups_94_to_122`＋七大群組範例表 |
| C-2 | 三種特徵串接，交給同一個 Logistic Regression | PowerPoint 原生圖形繪製的融合架構圖 |
| C-3 | 加入文體特徵後 BA 從 32.63% 提升至 37.49% | `p3_ablation_ba_and_paired_folds` |
| C-4 | 字形最關鍵，文體特徵對 RoBERTa 同樣有幫助 | `p4_stylo_group_permutation_E4`、`p4_stylo_gain_tfidf_vs_roberta` |

- 每頁附講者備忘稿（合計約 1,000 字，3.5–4 分鐘）與數據來源。
- 所有分數皆為 5-Fold GroupKFold（依 `prompt_id`）交叉驗證，**不是 Kaggle 排行榜成績**；每頁頁尾都有註明。
- 不含 Stacking、Soft Voting 與 Kaggle 部署細節。

## 資料夾內容

- `figures_slides/`：投影片用圖（由既有 results CSV 重畫，數字未重新計算）。
- [簡報 PDF](../C_checkpoint2_feature_engineering_slides.pdf) 可直接逐頁預覽。
- 產生簡報與配圖的程式已在 CP3 整理時移除，可從 git 歷史取回：`git show cc62234:part_c/C_final_presentation/checkpoint2_C_build/<檔名>`。
