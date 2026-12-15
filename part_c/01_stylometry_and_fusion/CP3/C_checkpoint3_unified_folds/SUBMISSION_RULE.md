# CP3 提交規則與判定規則（事前寫定）

寫定時間：2026-12-12 16:50 +0800。寫定時，統一 fold 下的 CP2、Fusion、Stacking **都還沒有重跑**，也沒有任何新分數。
本檔的 SHA-256 會記錄在每個 runner 的 `run_config.json`；runner 啟動時若找不到本檔，就拒絕執行。

## 1. 提交規則

只比較 Stacking 實驗（統一 fold）的兩個 OOF Balanced Accuracy：

- **S3 的 OOF BA ≥ S1 的 OOF BA → 提交 S3**（0.5 × S1 ＋ 0.5 × S2 等權重 Soft Voting）
- **否則 → 提交 S1**（Word＋Char TF-IDF＋122 文體特徵＋Logistic Regression，即 CP2 E4）

規則只看這一個數字，不看其他實驗、不看 Public Leaderboard；決定後只提交一次。
`decide_submission.py` 會依本規則自動判定，並把結果寫入 `results/submission_decision.json`。

## 2. 「可靠改善」的用語規則

任何比較 A → B，只有**同時**符合下列兩項，報告才可以寫「可靠改善」：

1. prompt 層級 cluster bootstrap（2,000 次，以 prompt_id 為單位重抽）的 BA 差異 95% 信賴區間**下界 > 0**
2. 5 折中**至少 4 折** B 的 BA 高於 A

反向同理才可寫「可靠變差」；其餘一律寫「無法判定」。
提交規則（第 1 節）和「可靠改善」是兩件事：S3 可能依規則被提交，但仍然只能寫「無法判定」。

## 3. 固定不變的實驗設定

- 外層 fold：`origin/part_a_checkpoint3:part_a/checkpoint3/results/shared_prompt_folds.csv`（Part D 的 StratifiedGroupKFold，fold 0–4），不重新切分。
- 內層切分維持原本的 GroupKFold（CP2 選 C：GroupKFold(3)；Fusion early stopping：GroupKFold(5) 第一折；Stacking 內層：GroupKFold(5)），都只在外層訓練集內切。
- Stacking S1 的 C：使用 CP2 E4 在**新 fold**上以內層 CV 選出的各折 C。
- 其餘超參數、種子（42；Fusion 分類頭 seed 0／1／2）、特徵定義都與 CP2／Fusion／Stacking 原版相同。
