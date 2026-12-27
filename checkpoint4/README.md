# Name That LLM · Checkpoint 4

給定一篇英文回答，在 18 個候選語言模型中辨認生成者。G10 用 2,699 篇回答、150 道題目做分組驗證，再用外部資料測試換題與換來源的影響。

**V12 K Contrast 在 Kaggle 公開榜首次達到 0.716，V13 Flash Syntax 同分。** 本頁採用步驟較少的 V12 說明主要成果。紀錄截至 2026 年 12 月 27 日，未包含 Private Leaderboard 成績。

[程式與驗證](CODE.md) · [Kaggle 公開程式](https://www.kaggle.com/code/shenryan/g10-name-that-llm-checkpoint-4-source) · [競賽首頁](https://www.kaggle.com/competitions/name-that-llm) · [歷次公開成績](results/public_scores.csv) · [資料與分享規則](https://www.kaggle.com/competitions/name-that-llm/rules)

![主要版本的 Kaggle 公開成績](figures/01_Public_Scores.png)

## 最高分架構

三路分類器先分別判讀每篇文章。初判出現特定的易混淆候選時，才用兩個 GLM 或 Kimi 與 Qwen 複核。最後在有同題證據時調整同組機率，沒有配對也能逐篇作答。

![V12 K Contrast 模型架構與回退路徑](figures/04_V12_K_Contrast.png)

[複核特徵設計](figures/12_V12_Experts.png) · [各類別的增益與損失](figures/13_Class_Contributions.png)

## 如何解讀實驗

| 比較 | 觀察 | 判斷 |
|---|---|---|
| [文體特徵](figures/06_Stylometry.png) | [加入文體後](figures/08_Validation_Gains.png)，TF-IDF 和 RoBERTa 五折平均 BA 分別增加 5.59 與 6.19 個百分點 | 兩條路線在五折都改善 |
| [同題文章數量](figures/11_Group_Size.png) | V8 固定每題評分的五篇，拿掉其他同題參照文章後，BA 降低 10.58 點 | 保留逐篇模型，降低分群失誤風險 |
| [C 加入重建的 D](results/cd_rebuilt.csv) | D 占 20% 時，改對 46 篇、改錯 43 篇，合併 BA 增加 0.11 點 | 增益區間跨零，未套用於 V12 |
| [D 的類別權重實驗](results/d_ablation.csv) | 完整題組 W21 比移除 D 的 W21x 高 1.74 點 | 僅能對已知訓練 ID 取得部分統計，屬離線對照 |
| [V12 逐步比較](results/v12_paired.csv) | 4,000 篇外部資料上，PB115、K Contrast 分別增加 1.038 與 0.469 點 | [逐類結果](results/v12_class_impact.csv)顯示第二步的改善集中於 Kimi |
| [V13 跨來源驗證](results/v13_validation.csv) | Flash Syntax 在 2,231 篇確認批改對 4 篇、改錯 3 篇 | 正式公榜與 V12 同分。另列的 Context Guard 僅做離線測試 |

平衡準確率（BA）是各類召回率的等權平均。各表的增量以百分點表示。完整題組、外部確認批和 Kaggle 公榜使用不同資料，不能直接換算。公開成績表保留 V10 初版重跑失敗紀錄，空白分數不計為零。

## 全組工作如何銜接

- [A 驗證基準](../part_a/checkpoint3/)固定共同題號切分，讓各組能用相同試題比較。
- [B 資料稽核](../part_b_eda/)核對欄位與[文章長度](figures/05_Length.png)。[長度分組表](results/length_comparison.csv)依空白計詞，列的是逐篇準確率。
- [C 文體研究](../part_c/01_stylometry_and_fusion/)將文體資訊接入 [S3 兩路分類](figures/07_S3.png)，再延伸到 [V9 Word 加 LoRA](figures/10_V9_Word_LoRA.png) 和[後續模型](../part_c/02_advanced_research/)。
- [D 模型訓練](../partD/)比較凍結、微調及 LoRA。以[巢狀驗證](figures/09_D_Nested_Validation.png)選擇[各折權重](results/d_weights.csv)，另以[凍結版](results/cd_frozen.csv)對照重建版。

V9 的 80% 與 20% 是分群及單篇分支的機率比例。C＋D 實驗另有獨立的混合比例。V12 三路係數作用在分數上，沒有使用 D 的預測。
