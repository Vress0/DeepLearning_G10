# 01 外部語料與對照實驗

保留 S3，加入用公開語料訓練的文字分類器。若要分辨改善來自分類器還是資料來源，可讓同一種分類器只使用每折的官方訓練文章，再比較兩者。

1. [audit_pool.py](evaluation/audit_pool.py) 檢查外部語料與官方文章的相似程度。[檢查結果](results/pool_audit.json)保留在本目錄。
2. [external.py](models/external.py) 擷取文字特徵並訓練分類器。[control.py](evaluation/control.py) 產生[官方資料對照](results/control.csv)。
3. [共用評估程式](../shared/evaluate.py) 產生 [S3 與融合結果](results/comparison.csv)。[V3](evaluation/evaluate_v3.py) 和 [V4](evaluation/evaluate_v4.py) 進一步比較校正和相對文體特徵。

外部語料的上游篩選曾參考官方訓練統計，解讀結果時要保留[這項限制](../05_generalization_analysis/reports/LEAKAGE_AUDIT.md)。

## 資料夾導覽

[models/](models/) 放分類器和校正程式，[evaluation/](evaluation/) 放語料檢查、對照與評估程式。比較各版本時可直接看 [results/](results/)。

[下一步：Qwen 特徵](../02_qwen_features/README.md)
