# Part A — Checkpoint 3｜共同固定折次驗證

團隊決定以 Part D 現有的 StratifiedGroupKFold 分配為共同驗證條件。CP2 原本的 GroupKFold / StratifiedKFold 對照實驗完整保留。本次僅新增 A 的基準模型在 D 固定分折下的結果，不變更 C、D 的模型或程式。

## 固定折次

- 來源：GitHub main 的 Part D Full Fine-tuning 五折實際 validation_predictions.csv，與 LoRA final 的五折逐筆比對一致。來源 tree: 4ff16de0a987ea3817448fde191b9c3fca1d366a。
- D 折次編號使用 0–4，對應資料夾 fold_1–fold_5。
- A、D 的 ID、prompt_id、真實 model 標籤共 2699 筆完全一致，150 個 prompt 各只分配到一折。
- 共同表：results/shared_prompt_folds.csv（150 筆；僅 prompt_id 和 fold，不附原文及標籤）。
- C 尚待重新執行並提供實際折次，**不應宣稱全組均已統一**。

## 重跑結果

保留 A 原始 Word(1–2) / Char(3–5) TF-IDF + Logistic Regression 特徵、超參數、固定種子 42；每折在訓練 fold 中獨立 fit。這次使用 scikit-learn 1.8.0，與 GitHub CP2 記錄的 1.6.1 不同，所以不可把新舊分數差完全歸因於 fold 分配。

| 指標 | A CP3（D 固定 Fold） |
|---|---:|
| 五折平均 Balanced Accuracy | 30.63% |
| 五折 BA 母體 SD（ddof=0） | 1.33 個百分點 |
| 五折 BA 樣本 SD（ddof=1） | 1.49 個百分點 |
| 五折平均 Macro-F1 | 28.94% |
| OOF Balanced Accuracy | 30.63% |
| OOF Macro-F1 | 29.24% |

每折均零 Prompt 重疊、包含18類，全部 2699 筆只驗證一次。詳細結果見 results/。上述數據是本地交叉驗證，不是 Kaggle 成績。

## 重現

解壓縮後將 part_a_validation/checkpoint3 加入原 repo（不覆蓋 CP2）；從 repo 根目錄執行：

```bash
python part_a_validation/checkpoint3/unified_validation.py --repo . --data /path/to/train.csv
```

其他模型直接讀取共同表，以 prompt_id 對應每篇資料，fold 0–4 依次作為 validation，其餘折訓練。不要再次呼叫 splitter 生成新分折；注意若程式以 1–5 顯示，需明確加一並保持對應。重新核對 C 的逐篇實際 fold ID 後再更新全組比較數據。以上檔案尚未推送 GitHub。
