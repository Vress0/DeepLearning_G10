# CP3 最終彙整程式測試紀錄

來源：`Vress0/DeepLearning_G10` 的 main 快照 `d7b8330a2c28eed89603ff825c93f9a39d2c5823`，2026-12-12。

## 1. 直接核對 GitHub 來源

透過 GitHub 連線讀取固定快照的實際檔案（唯讀）：

- A 與 C 共用表：相同 Git blob `8e1a2de3e49390a452f765a2ed1c3f463bada3b0`，150/150。
- D Full Fine-tuning 與 LoRA final 各五份實際 validation_predictions.csv：各 2,699 個唯一 ID；各 2,699/2,699 與共用表一致，兩組 ID、prompt、真實標籤及 fold 逐篇相同。
- A CP2 的 fold_assignments.csv：2,699/2,699 個 ID、prompt、真實標籤與 D 相同。CP2 舊折次不要求相同。
- C CP2／Fusion／Stacking：三份 run_config.json 皆記載共用表 SHA-256 一致、與 D 逐篇 fold 一致且非 smoke test。C 的逐篇快取未上傳，不能宣稱本次直接重驗 C 每篇預測。
- 讀取 A/C/D 各折原始 BA、Macro-F1、既有摘要及 C 提交決策，供重算。

## 2. 本機 Python 執行測試

未在本機完整 clone 私有 repo；測試使用最小輸入鏡像：A 原始 CP2/CP3 ZIP 內的實際 CSV/JSON、已在 GitHub 核對的相同 ID/prompt/標籤/折次重建 D 所需欄位（不含預測標籤及原文）、C 共用表和已讀取紀錄的必要欄位、實際讀取的 C/D 五折 BA/F1 數值及既有摘要的 12 位小數欄位。該鏡像不列入成果包。此測試不是完整 repo 直接執行或模型重訓。

| 測試 | 結果 |
|---|---|
| `verify_folds.py` 正常輸入 | PASS；11 筆核對紀錄，5 折分布 |
| `aggregate_results.py` 正常輸入 | PASS；21 項實驗、105 筆折次分數 |
| 與既有彙整比對 | PASS；63/63 個數值一致（絕對誤差 ≤ 1e-11） |
| C 共用表錯誤 fold | PASS；拒絕錯誤輸入 |
| D LoRA 重複文章 ID | PASS；拒絕錯誤輸入 |
| C Fusion smoke=true | PASS；拒絕錯誤輸入 |
| D 模型 fold 重複 | PASS；拒絕錯誤輸入 |
| C 原始分數與摘要不一致 | PASS；拒絕錯誤輸入 |
| Windows CRLF 行尾轉換 | PASS；正規化後核對成功 |

## 3. 在專案中完整重現

解壓縮並放入包含上述 A/C/D 成果的本機 repo，從根目錄執行 README 中兩支程式。預期印出 PASS。若未來更新模型或來源檔案，重新核對並更新報告中的模型選擇及統計結論；不可沿用本快照結論而不檢查。

本次沒有推送 GitHub、修改其他組員檔案、訓練新模型或測得 Kaggle 分數。
