# Checkpoint 2 防洩漏稽核報告（Data Leakage Audit）

**稽核對象**：`C_checkpoint2_feature_engineering/`（`cp2_experiments.py`、`stylo_features.py` 與 Notebook 流程）
**稽核日期**：2026-12-08　**執行者**：C｜沈品沅（AI 助手協助撰寫程式）
**方法**：程式碼審查＋ 8 項可重現的自動檢查（`audit/audit_cp2_leakage.py`；結果存在 `audit/audit_results/`）。
**原則**：唯讀。沒有修改 CP2 任何檔案，也沒有重跑 CP2 的正式實驗；A3 與 A5 是新增的檢查性執行，結果只存在本資料夾。

## 結論

**沒有發現計算層面的資料洩漏。** 8 項自動檢查全部通過：外層驗證集的文字、特徵、標籤與 prompt_id 都沒有進入任何 fit 步驟；標籤打亂後，融合模型的 BA 回到隨機水準。CP2 報告的分數可以視為「新 prompt 上的泛化能力」的合理估計。不過，有幾個**設計層面**的風險無法用程式排除，已列在第 3 節，報告時應一併說明。

---

## 1. 自動檢查結果

| 編號 | 檢查內容 | 結果 | 關鍵數據 |
|---|---|---|---|
| A1 | 外層 fold：重新產生的切分與 CP2 `folds.csv` 相同；prompt 不跨折 | ✅ PASS | 2,699 篇逐篇相同；每個 prompt 只在 1 折；5 折訓練／驗證 prompt 交集都是 0 |
| A2 | 內層切分（選 C 用）只在外層訓練集內 | ✅ PASS | 15 個內層切分（5 × 3）使用的外層驗證列數 = 0；內層 prompt 也互不重疊 |
| A3 | 攔截 `build_matrices`，追蹤 E4／E5a／E5b 每一次 fit 的列索引 | ✅ PASS | 12 次呼叫中，fit 用到外層驗證列 = 0；最後一次 fit 恰好等於外層訓練集 |
| A4 | 驗證集擾動不變性：破壞驗證列的文字（反轉＋插入字形）、文體特徵（乘上 0.1–10 倍）、標籤（打亂）、prompt_id（冒用訓練 prompt） | ✅ PASS | 7 種設定（word、char、char 正規化、僅文體、融合、融合＋MI、融合＋η²）的訓練矩陣與篩選結果都完全相同（最大差異 0.0） |
| A5 | 標籤置換健全性：把 18 類標籤隨機打亂後跑完整巢狀 CV | ✅ PASS | E3 BA = 0.0557 ± 0.0094、E4 BA = 0.0510 ± 0.0052；隨機 = 0.0556（原本 0.3301、0.3749） |
| A6 | 文體特徵無狀態：單篇計算 = 批次計算；程式碼（AST，排除說明文字）不存取 model／prompt_id／id／provider／fold | ✅ PASS | 200 篇最大差異 0.0；沒有禁止的名稱 |
| A7 | 資料層級：不同 prompt 之間是否有重複或近似重複的文章 | ✅ PASS | 完全重複 0 篇；char 5-gram cosine ≥ 0.8 的配對 0 組；不同 prompt 之間的最高相似度 0.32 |
| A8 | 靜態掃描所有 fit／統計量計算的位置 | ✅ 已列出 | 12 處（`A8_fit_call_sites.csv`），逐一人工確認都只作用在訓練索引 |

**補充說明**
- A3 為了追蹤索引，把 C 網格縮成 1 個值；這不改變程式路徑（`build_matrices` 的呼叫方式相同）。
- A5 中 E4 的第 3、4 折選到 C = 0.001，模型幾乎只預測單一類別（BA 剛好 1/18、Macro F1 ≈ 0.004）。這正是「沒有訊號」時的預期行為。
- A4 是最直接的證據：即使把驗證集改得面目全非，訓練時看到的東西完全不變，所以驗證集資訊不可能影響模型。

## 2. 程式碼審查重點（逐項確認）

| 步驟 | 位置 | fit 用的資料 |
|---|---|---|
| Word／Char TF-IDF（詞彙表、IDF、`min_df`） | `build_matrices` | `texts[tr]` |
| 標點正規化（S2／S3） | `normalize_punct` | 逐篇字元替換，無狀態 |
| 文體特徵萃取 | `stylo_features.extract_features` | 逐篇，無狀態；Punkt 是外部預訓練模型（WSJ），沒有用本資料訓練 |
| 名目特徵 one-hot | `expand_stylo` | 類別固定（0–3），無狀態 |
| 移除常數欄、標準化（mean／std） | `StyloBlock.fit_transform` | `F.iloc[tr]` |
| MI 篩選（含打亂標籤的基準） | `StyloBlock`（mode="mi"） | `F.iloc[tr]`、`y[tr]` |
| η² 篩選 | `StyloBlock`（mode="eta"） | `F.iloc[tr]`、`y[tr]`、`groups[tr]` |
| 選 C | `run_outer_fold` 的內層迴圈 | 只在外層訓練集內的 3 個內層切分；外層驗證集只用於最後評分 |
| 分類器 | `_fit_predict` | `Xtr`、`y[tr]` |
| 置換重要性、bootstrap、混淆矩陣 | 評估階段 | 只讀取已完成的預測，不影響模型 |

## 3. 設計層面的風險（無法用程式排除，應在報告中揭露）

1. **特徵設計參考了全部訓練資料的 EDA**：CP1 用全部 2,699 篇（包含之後每一折的驗證 prompt）做描述分析，CP2 的部分新特徵（例如 `has_emdash`、`emdash_sent_share`）是依據這些觀察設計的。這不是計算上的洩漏（每折的 fit 都正確），但屬於「研究者自由度」，可能讓 CV 分數略為樂觀。緩解：大多數特徵是常見的文體特徵（標點、功能詞、句長），而且 CP1 的 η² 篩選在 CP2 已改為折內重做（E5b）。
2. **C 網格在開發過程中擴大過一次**：原本是 0.01–100；冒煙測試時發現內層 CV 選到邊界值，於是在正式執行前改成 0.001–1000，並套用到所有實驗。那次測試的輸出也包含外層分數；判斷依據是內層選到邊界，風險低，但仍應揭露。
3. **事後分析**：融合權重敏感度、S6、E2 → E3 與 S3 → E4 的比較，都是在看過主要結果之後才加入的。這些都標示為補充分析，沒有用來選模型；**權重 0.5 的 0.3867 不能當作模型的表現**。
4. **從多個實驗中挑最好的**：E4 是事前設定的主要比較（E2 → E4），所以這組比較本身沒有問題；但「6 個主實驗中最高分」的絕對數值有輕微的勝者偏誤（winner's curse）。
5. **bootstrap 的範圍**：CI 只重抽驗證預測，沒有重新訓練模型，因此沒有包含訓練資料抽樣的變異。
6. **Q5 的循環論證**：CP1 的 profile_r 與分類器使用相近特徵、同一批資料（CP2 報告已說明，並以沒有文體特徵的 E1／E2 作為對照）。
7. **測試集**：CP2 沒有讀取 `test.csv` 或任何測試標籤。隱藏測試集的分布與字形處理方式未知，屬於泛化風險，不是洩漏。

## 4. 對後續整合（D 組）的要求

延伸自本稽核，`stylo_kit` 把相同規則寫進程式與測試：每折 fit `StyloFeaturizer`、early stopping 只看外層訓練集內的 `es_idx`、與 CP2 相同的 fold。詳見 `INTEGRATION_GUIDE_for_D.md` §4。建議 D 組的實驗也做一次 A5 式的標籤打亂檢查。

## 5. 重現方式

```bash
cd part_c/01_stylometry_and_fusion/CP2/C_integration_kit
PYTHONDONTWRITEBYTECODE=1 ../../CP1/C_stylometric_analysis/.venv/bin/python audit/audit_cp2_leakage.py
```
約 4 分鐘（Apple M5）。輸出：`audit/audit_results/audit_summary.json`、`A2_inner_splits.csv`、`A3_fit_index_trace.csv`、`A4_validation_perturbation.csv`、`A5_label_permutation.csv`、`A7_near_duplicates_cross_prompt.csv`、`A8_fit_call_sites.csv`、`audit_log.txt`。
