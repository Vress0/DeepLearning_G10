# Checkpoint 2｜C 部分簡報（4 頁正文）建置檔

輸出：`../C_checkpoint2_feature_engineering_slides.pptx`（可編輯）；預覽 PDF 由 `--export` 產生於同一層。

| 頁 | 標題（研究重點） | 圖 |
|---|---|---|
| C-1 | 把 LLM 的寫作習慣變成 122 個文體特徵 | `p1_feature_groups_94_to_122`＋七大群組範例表 |
| C-2 | 三種特徵串接，交給同一個 Logistic Regression | PowerPoint 原生圖形繪製的融合架構圖 |
| C-3 | 加入文體特徵後 BA 從 32.63% 提升至 37.49% | `p3_ablation_ba_and_paired_folds` |
| C-4 | 字形最關鍵，文體特徵對 RoBERTa 同樣有幫助 | `p4_stylo_group_permutation_E4`、`p4_stylo_gain_tfidf_vs_roberta` |

- 每頁附講者備忘稿（合計約 1,000 字，3.5–4 分鐘）與數據來源。
- 所有分數皆為 5-Fold GroupKFold（依 `prompt_id`）交叉驗證，**不是 Kaggle 排行榜成績**；每頁頁尾都有註明。
- 不含 Stacking、Soft Voting 與 Kaggle 部署細節。
- 樣式沿用 Checkpoint 1（`C_stylometric_analysis/make_slides.py`）：16:9、Microsoft JhengHei＋Arial、同一組色票與頁尾。

## 資料來源與再現

- `make_slide_figures_cp2.py`：只讀既有 CSV（`C_checkpoint2_feature_engineering/results/`、`C_transformer_fusion/results/`），不重新訓練或計算統計量，用 CP1 色票重畫投影片尺寸的圖。完整原圖仍在各自的 `figures/`。
- `make_slides_cp2.py`：建置前核對 31 項投影片數字與 CSV 一致，不一致就停止。檔案已存在時須加 `--overwrite-own`，避免誤覆蓋。

```bash
cd FinalProject/C_final_presentation/checkpoint2_C_build
PY=../../C_stylometric_analysis/.venv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY make_slide_figures_cp2.py
PYTHONDONTWRITEBYTECODE=1 $PY make_slides_cp2.py --overwrite-own --export   # --export：以 Microsoft PowerPoint 輸出 PDF 與 preview/
```

`--export` 需要 Microsoft PowerPoint 沒有開著同名檔案，且沒有待處理的對話框。第一次存到這個資料夾時，PowerPoint 可能會要求授與檔案存取權限。
