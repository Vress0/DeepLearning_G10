# G10 第一輪分工和提交決策

**12 月 15 日更新**　組長已完成 A（SmolLM2-1.7B）。A、B 與 7B 均已回收，[A、B 及合併對照](../../05_generalization_analysis/reports/NEXT_STEPS.md) 已完成。待回收 C 的 7B LoRA 第 1 折，詳見[組長操作說明](../../05_generalization_analysis/reports/OWNER.md)。下列分工表保留原始規劃，無須重跑已完成的任務。

目標是測試哪一個凍結語言模型，能在 V5 基礎上提供穩定的辨識訊號。V5 是公開榜基準，V7 是本機分群對照。本輪不重跑 V6，也不另開 LoRA 折次。

## 開始前

先在 [Kaggle Team](https://www.kaggle.com/competitions/name-that-llm/team) 確認合隊成功，再私下分發程式碼、資料衍生結果。尚未合隊時，每個人只做自己的獨立實驗，不交換解法或代交。依[本場規則](https://www.kaggle.com/competitions/name-that-llm/rules)，隊伍上限 5 人，每天上限 5 次提交，最終評分最多選 2 份。合隊後先看系統實際剩餘次數。指定一人統一送出。

## 分工

| 負責人 | 檔案與硬體 | 產物 |
|---|---|---|
| 組長 | [Qwen2.5-7B](../notebooks/g10_owner_qwen7b.ipynb)，A100，讀取本機 local/g10_texts.csv | g10_Qwen7B.csv |
| A | [SmolLM2-1.7B](../../shared/team_colab/A_SmolLM2.ipynb)，T4，讀取競賽原始 train.csv | g10_A.csv |
| B | [Qwen2.5-0.5B](../../shared/team_colab/B_Qwen05.ipynb)，T4，讀取競賽原始 train.csv | g10_B.csv |
| 組長的 Mac | [按折訓練與比較](../scripts/run_mac.command)，可先用現有快取 | local/team_results/round_*/summary.csv 及 folds.csv |

先跑組長與 A。只有一位同學就先做 A，有兩位可一起做。B 用於檢驗額外的小模型能否提供互補訊號。額外同學可負責重現、錯例分析及報告。只有組長這組會比較 7B 替換 1.5B 及同時加入兩者。A、B 先固定 V5 再逐一加特徵。

Colab 先全部執行，預設只取 64 篇。按各自的試跑估時和即時費率決定是否繼續。只把最後一格的 RUN_FULL 改為 True 並執行該格。下載後中斷並刪除執行階段。回傳檔無須解壓，保留原檔名。這些 CSV 只供本機驗證。

## Mac 收件與驗證

把 CSV 放在「下載項目」。每收到一份就可以執行，不必等齊。於專案根目錄執行下列命令，或在 Finder 雙擊 run_mac.command。

```sh
./part_c/02_advanced_research/02_qwen_features/scripts/run_mac.command
```

無參數時只找 Downloads 中的三個指定檔名，未找到就重跑 V5、V7。也能在命令後指定一個或多個 CSV 路徑。程式會核對雜湊、模型版本、欄位及 2,699 個 ID。相同任務組合重跑時更新同一份本機摘要。需要本專案既有 CP3 和 V5 快取。只在 Mac 訓練文體分類器，重用 S3 折外分數、外部分類器與文字特徵，無須 GPU。

每次沿用五折題目隔離。每折完整驗證一次，加上每題五篇、類別不均、每題隨機保留一至該題全部篇數三種情境，各抽樣五次，共 80 組。每個情境先按折平均。各分數是本機 Balanced Accuracy，不能預測公開榜。

## 何時提交

本輪建議先固定一個保守條件。完整五折至少三折勝過 V5，且完整、五篇、不均和隨機篇數四種平均都不低於 V5，才標成 review。這是組內初篩，未證明統計顯著，也不是 Kaggle 規則。再看逐類錯誤、能否掛載相同離線模型及隱藏重跑成本。確認後才考慮只送一份，沒有合格候選就保留額度。V7 這輪僅比較分群，職責和模型特徵實驗分開。

| 本次 Mac 比較 | 完整 | 每題五篇 | 類別不均 | 隨機篇數 |
|---|---:|---:|---:|---:|
| V5 | 60.97% | 52.38% | 56.33% | 56.28% |
| V7 雙分群 | 61.34% | 52.71% | 56.24% | 56.41% |

V7 完整驗證四折勝出、一折平手，但未通過類別不均情境。V5 保留為公榜基準。後續 V8 已通過四種情境的初篩。
