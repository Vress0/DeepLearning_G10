# G10｜M5、Qwen 7B 與 V8 實驗紀錄

2026 年 12 月 15 日。依組長提供的 Kaggle 提交截圖，[V8 Version 1](../../06_kaggle_submission/notebooks/g10_v8_matching.ipynb) 已成功評分，公開分數 0.464，低於 [V5 Version 1](../../06_kaggle_submission/notebooks/g10_v5_qwen.ipynb) 的 0.473。V5 繼續作為公開榜基準。下表全為本機五折平均 Balanced Accuracy，另見[結果反轉的分析](../../05_generalization_analysis/reports/EXPERIMENT_REPORT.md)。

| 方案 | 完整 | 每題五篇 | 類別不均 | 隨機篇數 |
|---|---:|---:|---:|---:|
| V5，Qwen 1.5B | 60.97% | 52.38% | 56.33% | 56.28% |
| V5，加入 7B | 61.12% | 52.09% | 56.46% | 56.55% |
| V7，雙分群 | 61.34% | 52.71% | 56.24% | 56.41% |
| 只更換 V5 的匹配方法 | 63.01% | 53.11% | 58.24% | 58.37% |
| **V8，雙分群與軟性匹配** | **63.57%** | **53.50%** | **58.53%** | **58.57%** |
| V8，加入 7B | 63.42% | 53.58% | 58.67% | 59.02% |
| V8，7B 取代 1.5B | 63.31% | 53.50% | 58.58% | 58.99% |
| V8，加入 M5 微調的 RoBERTa | 63.46% | 53.76% | 59.00% | 58.80% |

各折保留 30 個不同題目，所有訓練與驗證題目互斥。每折評估一次完整題組和三種抽樣各五次，共 80 組。驗證題號只用於抽樣和統計。每次由當批文字重新推斷分群。完整五折 2,699 篇，V8 相較 V5 改對 124 篇、改錯 54 篇，五折皆有改善。以題目為單位配對重抽 2,000 次，合併折外預測的分數差約 +2.59 個百分點，95% 區間約 +1.67 到 +3.63 個百分點。這個區間只反映既有預測的抽樣波動，沒有涵蓋反覆比較和模型選擇。外部語料的上游篩選曾使用官方訓練集的標點統計，這些分數屬於探索結果。

## V8 的改動

當同題的兩篇文章都偏向同一個模型時，[軟性匹配](../models/matching.py) 依各自的其他選項調整分數。每個類別在題組內有一個保留位置，每篇另有先驗權重 1% 的自由選項，允許同一模型重複出現。以 20 輪訊息傳遞近似邊際機率，在 V5 和 V7 各自的分群上計算後等權平均。孤立文章使用逐篇機率。標籤不必全部出現。若隱藏資料中同題同模型重複很多或文字分群錯誤，這個偏好可能降低分數。

[組長的 Colab](../../02_qwen_features/notebooks/g10_owner_qwen7b.ipynb) 已產出 2,699 篇、每篇六個特徵，已核對 ID、數值、輸入檔雜湊、模型版本與 BF16 精度。使用凍結的 Qwen2.5-7B。加入 7B 後 V8 的完整題組淨少答對四篇，三種抽樣情境略有改善。考量多掛載一個模型和隱藏重跑所需的資源，本次 Notebook 維持 1.5B。保留 7B 特徵供後續分析。

另用 `--cap 5 --seed 20261215` 重新抽樣，V5 為 50.94%，V8 為 53.52%，此抽樣的五折均上升。這是同一批題目更換保留的文章，未視為新的獨立測試集。

可直接查閱[四種情境彙總](../results/v8_summary.csv)、[逐折與各次抽樣](../results/v8_folds.csv)、[配對重抽樣](../results/v8_comparison.csv)和[各類別召回率](../results/v8_recall.csv)。`review` 僅比較各候選與 V5，判讀追加模型的效益時需比較對應的 V8 列。

## Mac 執行方式

Apple M5 以 MPS 執行五折訓練及驗證共約 14 分 28 秒。每折的編碼器和分類頭抽查權重均有更新。微調後的 RoBERTa 單獨為 30.34%。在匹配前以 15% 權重加入標準化的 RoBERTa 分數，完整題組比 V8 少答對三篇，但在每題五篇、類別不均、隨機篇數分別增加約 0.25、0.47、0.23 個百分點。這項實驗留作備選。V8 的原始 S3 部分仍使用凍結的 RoBERTa。

在專案根目錄執行以下命令，也可以雙擊第一個檔案。需要現有的 CP2 Python 環境、CP3 權重和快取，以及本機 V5 特徵。命令只做本機計算。

```sh
./part_c/02_advanced_research/03_clustering_matching/scripts/run_mps.command
./part_c/02_advanced_research/03_clustering_matching/scripts/run_mps.command --fold 0
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v8 --fast --fold all
```

- [MPS 訓練](../features/mac_roberta.py) 直接讀取 c-s3-assets 的 RoBERTa-base。固定嵌入層，微調 12 層編碼器及平均值與標準差池化後的分類頭，共 85,085,202 個可訓練參數。採 BF16 自動混合精度、AdamW、三輪訓練和按長度分批，關閉不支援運算的 CPU 回退。最長文章 387 tokens，沒有截斷。
- 每折獨立載入初始模型。完成後只存驗證預測、權重變化量與核對資訊於 `local/mac_roberta/fold*.npz`。保留預測供交叉驗證，沒有保存微調後的模型權重。中斷後重啟會略過已通過簽章與 ID 檢查的完整折次，從中斷的那一折重新開始。
- [本機比較](../evaluation/evaluate_mac.py) 讀取各折輸出。若已有 `local/g10_Qwen7B.csv`，一併比較 7B。CPU 另測同題相對排名與 Extra Trees。文體、用詞及符號的延伸實驗可從 `part_c/02_advanced_research` 載入 `. ./shared/env.sh` 後執行 `python 03_clustering_matching/evaluation/evaluate_mac.py --mode cpu --words --qwen7b local/g10_Qwen7B.csv`。
- [run_mac.command](../../02_qwen_features/scripts/run_mac.command) 仍供收取 Colab CSV 使用。這條命令只跑 CPU 比較，不會啟動另一輪 GPU 微調。

## Kaggle 版本

由 [build_v8.py](../../06_kaggle_submission/builders/build_v8.py) 從 V7 產生獨立的 [g10_v8_matching.ipynb](../../06_kaggle_submission/notebooks/g10_v8_matching.ipynb)。使用與 V5 相同的 GPU、Internet Off、競賽資料、c-s3-assets、NTL public in-style pool v1 及 Qwen2.5 基礎模型 1.5B v1。V8 在 Kaggle 重新計算特徵，不需要上傳 Mac 的折外預測或 Colab 的 CSV。

本機快速模擬使用原有折外分數和文字特徵。五折均通過 Parquet 格式與 ID 核對。以快取輸入執行 Notebook 新增的推論步驟，2,699 個標籤與打亂順序的模擬輸出逐筆一致。另以 4,000 筆重複取樣檢查輸出尺寸與數值。這些檢查無法驗證 Kaggle 的隱藏資料、完整執行時間與公開分數。
