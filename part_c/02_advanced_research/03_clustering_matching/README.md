# 03 同題分群與匹配

同一題的回答常共用詞彙。推論時先用文章文字估計哪些回答可能同題，再調整群內各篇的模型機率。驗證題號只用來切分與分析。

| 版本 | 主要改動 |
|---|---|
| [V5](models/joint.py) | 依詞彙相似度分群，搭配[相對文體](features/relative_style.py) |
| [V7](models/v7.py) | 比較另一套分群和兩套預測的平均 |
| [V8](models/matching.py) | 用軟匹配調整兩套分群的預測 |
| [V9](models/v9.py) | 只用訓練文章估計 IDF，合併相同文字，另測字元片段確認 |

[早期版本比較](results/v8_summary.csv) · [V9 分群實驗](../05_generalization_analysis/reports/V9.md) · [本機實驗紀錄](reports/MAC_M5.md)

## 資料夾導覽

[features/](features/) 計算文章特徵，[models/](models/) 負責分群與匹配。[scripts/](scripts/) 啟動本機實驗，[evaluation/](evaluation/) 評估各版本。數據在 [results/](results/)，實驗紀錄在 [reports/](reports/)。

[下一步：LoRA 微調](../04_lora_finetuning/README.md)
