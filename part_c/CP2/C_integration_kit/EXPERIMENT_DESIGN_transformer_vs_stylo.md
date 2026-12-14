# 實驗設計：Transformer vs. Transformer + Stylometric Features

**狀態**：設計完成、程式與測試完成；**尚未執行**。本文件中的結果表格全部留白，必須等 D 組提供模型或 embedding 後才能填入。
**沿用**：Checkpoint 2 的 5-Fold GroupKFold（依 `prompt_id`，`random_state=42`）、Balanced Accuracy、prompt 層級 bootstrap。

---

> CP3 整理時已移除 `examples/`（給 D 組的使用範例，不屬於實驗本身）；需要時可從 git 歷史取回：`git show cc62234:part_c/C_integration_kit/examples/<檔名>`。

## 1. 研究問題與假設

**RQ**：在 Transformer 文章表示上加入 C 組的文體特徵，是否能提升 18 類 LLM 辨識的 Balanced Accuracy？

**為什麼這個問題不是理所當然**：CP2 證明文體特徵和 **TF-IDF** 互補（+4.85 pp，5/5 折）。但 Transformer 的 tokenizer 通常會把 `’` 與 `'`、`—` 與 `-` 視為不同 token，模型也可能自己學到句長與功能詞的分布，所以互補程度可能比較小，甚至沒有。這需要實驗確認，不能從 CP2 推論。

**事前宣告的假設**
- **H_T1**：T1（Transformer + 文體）的 BA 高於 T0（Transformer only）。
- **H_T2**：改善主要出現在**跨提供者**的辨識（提供者層級 BA 提高），而不是同家族版本之間（CP2 顯示文體特徵主要區分提供者）。

---

## 2. 實驗條件

| 條件 | 分類頭 `FusionHead(mode=…)` | 輸入 | 角色 |
|---|---|---|---|
| **T0_transformer** | `none` | Transformer 文章向量 | 對照組 |
| **T1_transformer_stylo** | `concat` | Transformer 向量 ＋ 文體向量（119 維） | **主要實驗組** |
| T2_transformer_stylo_gated（選用） | `gated` | 同 T1 | 融合方式的補充比較 |
| 參考：CP2 E2／E4 | — | Word + Char TF-IDF（± 文體） | 已完成（0.3263／0.3749），同一組 fold，可直接並列 |

T0 與 T1 **唯一的差別**是文體分支（`Linear(119→64) → GELU → Dropout`，約 8,800 個參數）。encoder、pooling、資料切分、隨機種子、optimizer、學習率、epoch 上限、early-stopping 規則全部相同。

---

## 3. 兩種執行協定

| | P1：凍結 embedding（已實作，可直接執行） | P2：端到端 fine-tuning（模板） |
|---|---|---|
| 適用 | D 組能對 2,699 篇產生固定向量（例如 encoder 的 mean／last-token pooling） | D 組用 LoRA 或全參數 fine-tuning |
| 程式 | `examples/04_compare_transformer_vs_stylo.py` + `stylo_kit.experiment` | `examples/05_finetune_template.py`（D 組替換 encoder／tokenize／超參數） |
| 成本 | 低（分類頭幾秒到幾分鐘） | 高（每個 fold × 每個條件都要 fine-tune 一次） |
| 解讀 | 文體特徵能否補充**固定**表示 | 文體特徵能否補充**微調後**的表示（更接近最終提交） |

建議先做 P1（成本低、可以快速判斷值不值得做 P2），再依結果決定是否做 P2。

---

## 4. 切分與防洩漏規則（兩種協定都必須遵守）

1. **外層**：與 CP2 `results/folds.csv` 完全相同的 5 折（`stylo_kit.cv.make_outer_folds`，程式會自動比對）。
2. **early stopping／選 epoch**：只能用 `split.es_idx`。這是在外層訓練集內，再用 `GroupKFold(5, shuffle=True, random_state=42)` 的第一個切分依 prompt 切出約 20% 的 prompt。**外層驗證集只在訓練結束後預測一次。**
3. **StyloFeaturizer**：每個外層 fold 只用 `split.train_idx` fit（標準化參數、移除常數欄）。
4. **Embedding**：凍結 encoder 是預訓練模型，與本資料無關，可以一次對全部文章計算。**如果 encoder 曾在本競賽資料上 fine-tune 過，就必須每個 fold 重新 fine-tune**，否則外層驗證集的資訊已經進入 embedding（P2 的情況）。
5. **超參數**：兩個條件使用相同、事前固定的設定（P1 預設：AdamW lr 1e-3、weight decay 1e-2、batch 64、最多 200 epoch、patience 20、dropout 0.1、文體分支 64 維）。若要調參，只能在外層訓練集內用內層切分調，且兩個條件的調參預算要相同。
6. **類別編碼**：固定使用 `stylo_kit.MODEL_ORDER`（不從資料 fit）。
7. 不使用 `model`、`prompt_id`、`id` 作為輸入特徵；不使用測試集標籤。

---

## 5. 隨機性與重複

- 每個條件 × 每個 fold 訓練 **3 個 seed**（0、1、2）。
- **主要指標**：每折以 3 個 seed 的平均機率（ensemble）預測，計算 BA。同時記錄每個 seed 的 BA，用來評估 seed 造成的變異。
- CPU 上的結果可重現（`tests/test_experiment.py` 已驗證）；GPU／MPS 可能有微小的非決定性，請在報告中註明裝置。

---

## 6. 評估與統計分析（與 CP2 相同）

| 指標 | 用途 |
|---|---|
| **Balanced Accuracy**（主要） | 每折 5 個數字 → 平均 ± 標準差 |
| Macro F1、Accuracy | 輔助 |
| 提供者層級 BA | 檢驗 H_T2 |
| 每類召回率、18 × 18 混淆矩陣 | 看改善或變差出現在哪些模型 |

**T0 → T1 的成對比較**（`ResultCollector.compare`）：各折差異（pp）、改善折數、OOF 差異、prompt 層級成對 bootstrap 95% CI（重抽 150 個 prompt，2,000 次）。

**事前宣告的判定規則**（看到結果之前就固定）：
- **可靠改善**：95% CI 下界 > 0 **且** 至少 4/5 折改善。
- **可靠變差**：95% CI 上界 < 0 **且** 至少 4/5 折變差。
- **無法判定**：其他情況（包含 CI 跨過 0）。即使平均差異看起來不小，也要照實寫「無法判定」。
- 無論結果為何，都要報告所有條件與所有 seed，不能只報最好的 seed 或最好的融合方式。

---

## 7. 補充分析（選做）

1. **H_T2**：比較 T0、T1 的提供者層級 BA，以及 Gemini 3.6／3.7／3.8、GPT-5.6 三版、Claude–GLM 這幾組的混淆率。
2. **Tokenizer 是否保留字形**：如果 D 的 tokenizer 把 `’` 正規化成 `'`，Transformer 就看不到字形，預期 T1 的改善會比較大（檢查方法見整合說明 §6）。
3. **文體特徵子集**：`StyloFeaturizer(feature_set="cp1")`（94 個）。CP2 顯示新增的 28 個特徵在融合時沒有幫助。
4. **modality dropout**：`HeadTrainConfig(modality_dropout=0.2)`，檢查模型是否過度依賴文體分支。

這些都屬於額外分析，必須和主要比較分開報告。

---

## 8. 結果報告模板（待填）

**表 A：各折 Balanced Accuracy（seed ensemble）**

| 條件 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | 平均 ± SD | 相對 T0（pp） | 改善折數 | 95% CI（pp） |
|---|---|---|---|---|---|---|---|---|---|
| T0_transformer | | | | | | | — | — | — |
| T1_transformer_stylo | | | | | | | | | |
| （T2 gated） | | | | | | | | | |
| 參考 CP2 E2 Word + Char TF-IDF | 0.3130 | 0.3333 | 0.3370 | 0.3278 | 0.3204 | 0.3263 ± 0.0097 | | | |
| 參考 CP2 E4 Word + Char + 文體 | 0.3778 | 0.3852 | 0.3685 | 0.3576 | 0.3852 | 0.3749 ± 0.0118 | | | |

**表 B：seed 變異**（每個條件 × 每折 3 個 seed 的 BA 範圍）

**表 C：成本**：embedding 產生時間、文體特徵萃取時間（CP2 實測 0.35 ms／篇）、訓練時間、4,000 篇推論時間估計。

---

## 9. 最終提交（Kaggle）時的使用方式（與 CV 分開）

1. 用**全部訓練資料** fit `StyloFeaturizer`（`examples/02` 會輸出 `full_train_featurizer.json`），並用全部訓練資料訓練最終模型。
2. 測試集只需要 `text`：`StyloFeaturizer.load_json(...).transform(test_texts)`。
3. Punkt 模型已內附在 `stylo_kit/nltk_data`，評分時不需要網路。
4. 不能用 CV 的外層驗證分數再去挑「最好的 fold 模型」當作最終模型的證據；最終模型的預期表現以 CV 平均為準。
