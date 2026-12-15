# 02 Qwen 特徵萃取

V5 用凍結的 Qwen 讀取文章，從每個 token 的預測分布計算六項統計，包括負對數機率、熵和命中率。這些數值會加入 V4 的分類特徵。

- [特徵定義](features/qwen_v5.py) · [Colab 萃取](notebooks/g10_v5_colab.ipynb) · [V5 評估](evaluation/evaluate_v5.py)
- [逐折實驗](results/v5_folds.csv)和[配對差值](results/v5_comparison.csv)區分逐篇與同題比較。加入 Qwen 後，兩者的合併折外平衡準確率分別提高約 0.15 與 1.00 個百分點。
- [其他模型對照](reports/ROUND1.md)與[團隊工作包](../shared/team_colab/)記錄不同模型的分工和回收方式。

## 資料夾導覽

[features/](features/) 定義特徵，[notebooks/](notebooks/) 在 Colab 執行萃取。[scripts/](scripts/) 啟動本機實驗，[evaluation/](evaluation/) 比較模型。數據在 [results/](results/)，分工紀錄在 [reports/](reports/)。

[下一步：同題分群與匹配](../03_clustering_matching/README.md)
