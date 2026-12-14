# C_experiment_code — Part C 核心程式導覽

CP3 的結果靠下面 7 個檔案就能說明，照編號順序看。連結指向原檔（實際執行的版本）。

| # | 檔案 | 看什麼 | 回答的問題 |
|---|---|---|---|
| 1 | [`cp3_common.py`](../../C_checkpoint3_unified_folds/cp3_common.py) | `load_unified_folds`：讀 Part D 的固定 fold，檢查 prompt 不跨折、每折 18 類 | 怎麼避免資料洩漏？ |
| 2 | [`stylo_features.py`](../../CP2/C_checkpoint2_feature_engineering/stylo_features.py) | 檔頭說明＋`FEATURE_GROUPS`：特徵分哪幾類、為什麼保留原始標點字形 | 文體特徵是什麼？ |
| 3 | [`run_cp2.py`](../../C_checkpoint3_unified_folds/run_cp2.py) | E1–E5 怎麼跑，重點是 E2 → E4 | TF-IDF 加文體有沒有用？（+5.6 pp） |
| 4 | [`cp2_experiments.py`](../../CP2/C_checkpoint2_feature_engineering/cp2_experiments.py) | `StyloBlock`、`build_matrices`、`run_outer_fold` | 文體特徵怎麼接上 TF-IDF？C 怎麼選？ |
| 5 | [`run_fusion.py`](../../C_checkpoint3_unified_folds/run_fusion.py) | T0 → T1 怎麼跑 | RoBERTa 加文體有沒有用？（+6.2 pp） |
| 6 | [`torch_fusion.py`](../../CP2/C_integration_kit/stylo_kit/torch_fusion.py) | `FusionHead` | 融合模型長怎樣？ |
| 7 | [`decide_submission.py`](../../C_checkpoint3_unified_folds/decide_submission.py) | 套用事前規則（[`SUBMISSION_RULE.md`](../../C_checkpoint3_unified_folds/SUBMISSION_RULE.md)）：S3 ≥ S1 → 提交 S3 | 為什麼選 S3？ |

奇數號是主程式（實驗怎麼跑），偶數號是它用到的零件（細節）。執行方式見 [`C_checkpoint3_unified_folds/README.md`](../../C_checkpoint3_unified_folds/README.md)。
