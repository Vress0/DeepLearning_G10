# 期末簡報內容：文體特徵能補充哪些文字表示？——Name That LLM（C 組完整成果）

> **範圍**：整合 C 組三個階段——①文體特徵工程（Checkpoint 1–2）、②Transformer Fusion、③Ensemble——以及最終 Kaggle 提交。
> **數字來源**：全部來自各資料夾 `results/` 的實際執行結果（逐頁標註）；沒有任何數字是估計或挑選後的結果。
> **建議長度**：正文 12 頁（約 15 分鐘）＋ 備用 4 頁。每頁一個主要訊息，標題即結論。
> **一致的判定規則（三個階段都在看結果前固定）**：prompt 層級 paired bootstrap 95% CI 下界 > 0 **且** 至少 4/5 折改善，才稱為「可靠改善」。

---

## 第 1 頁｜題目與挑戰

**標題**：從一段短文猜出是 18 個 LLM 中的哪一個寫的——而且題目在測試時是新的

- 任務：Kaggle *Name That LLM*，18 類模型作者辨識（6 家公司：OpenAI、Google、Anthropic、ZAI、Qwen、Moonshot）。
- 資料：2,699 篇訓練文章、150 個 prompt；測試集約 4,000 篇、**全部來自沒看過的 prompt**。
- 評分：Balanced Accuracy（18 類召回率平均）；隨機猜測 = 1/18 = 0.056。
- **挑戰**：同一題的 18 篇內容高度相似 → 模型很容易學到「題目」而不是「作者」。

**驗證設計（全專題共用）**：5-Fold GroupKFold（依 `prompt_id`，random_state = 42）；所有需要學習的步驟（TF-IDF、標準化、分類器、權重）只在訓練折 fit。

**講者備忘稿**：
> 這個任務最大的陷阱是題目。如果同一題的文章同時出現在訓練和驗證，模型可以靠內容猜對，但測試集的題目都是新的。所以我們從第一天就固定用 prompt 分組的 5 折交叉驗證，所有比較都用同一組切分。

---

## 第 2 頁｜研究問題與三個階段

**標題**：一條主線：手工文體特徵是否提供文字表示學不到的資訊？

| 階段 | 問題 | 方法 |
|---|---|---|
| ① 文體特徵工程（CP1–CP2） | 文體特徵能補充 TF-IDF 嗎？ | 122 個文體特徵；消融實驗 E1–E5 |
| ② Transformer Fusion | 換成 Transformer 之後還需要嗎？ | 凍結 RoBERTa ± 文體特徵（T0／T1／T2） |
| ③ Ensemble | 兩種文字表示能不能互補？ | Soft voting、加權、Stacking（S1–S5） |

**圖**：三階段流程圖（左 → 右：特徵 → 融合 → 集成 → 提交）。

---

## 第 3 頁｜階段①發現：模型的「字形習慣」比用詞更能辨識作者

**標題**：同一種標點，各家選用不同的 Unicode 字形；這是少數「模型效應大於題目效應」的特徵

- Gemini 4 個模型 99.3–100% 的文章**沒有** em dash「—」；Claude 與 GLM 只有 16.8–37.3% 沒有。
- Claude 與 GLM 共 7 個模型**沒有任何一篇**使用彎撇號 ’；GPT 以彎撇號為主。
- 變異拆解（η²）：80 個特徵中只有 **5 個**的模型效應大於題目效應，全部與 em dash 或撇號有關（例：em dash 頻率 模型 36.8% vs 題目 7.3%）。
- 平均句長、詞長、詞彙多樣性主要由**題目**決定（題目 η² 39–55%）。

**圖**：`C_stylometric_analysis/figures_slides/s1_unicode_glyph_choice.png`
**出處**：`C_stylometric_analysis/research_findings.md`

**講者備忘稿**：
> 第一階段的 EDA 發現，最能區分模型的不是寫了什麼，而是用哪一種符號。例如 Gemini 幾乎不用 em dash，Claude 從不用彎撇號。我們做了變異拆解，發現大多數文體特徵其實反映的是題目，只有字形相關的特徵是模型效應比較大。這也提醒我們：處理文字時不能做 Unicode 正規化，否則會把最重要的線索抹掉。

---

## 第 4 頁｜階段①方法：122 個文體特徵與防洩漏的融合方式

**標題**：無狀態萃取 ＋ 折內標準化，讓文體特徵可以安全地和 TF-IDF 融合

- **122 個特徵**＝CP1 的 94 個（標點字形、句法、詞彙、功能詞……）＋ CP2 新增 28 個。
- **無狀態**：每篇的特徵只由自己的文字決定 → 可以先對全部文章計算。
- **折內前處理**：one-hot（名目字形）→ 去除常數欄 → 只用訓練折的平均與標準差標準化 → 截斷 ±5。
- **融合**：Word 1–2 TF-IDF ＋ Char 1–5 TF-IDF（保留原始 Unicode）＋ 文體區塊（乘上 1/√d，避免 119 維被 15 萬維 TF-IDF 淹沒）→ Logistic Regression；C 以內層 GroupKFold(3) 選擇。
- 成本：文體特徵 0.35 ms／篇。

---

## 第 5 頁｜階段①結果：文體特徵讓 TF-IDF 穩定提升 4.9 pp

**標題**：加入 122 個文體特徵，BA 從 0.326 → 0.375（5/5 折改善，95% CI [+3.1, +6.6] pp）

| 實驗 | 特徵 | BA（5 折平均 ± SD） |
|---|---|---|
| E1 | Word TF-IDF | 0.2845 ± 0.0122 |
| E2 | Word ＋ Char TF-IDF（基準） | 0.3263 ± 0.0097 |
| E3 | 只有文體特徵（122 個） | 0.3301 ± 0.0094 |
| **E4** | **Word ＋ Char ＋ 文體** | **0.3749 ± 0.0118** |
| E5a／E5b | ＋ 文體（MI／η² 篩選） | 0.3712／0.3386 |

- 只用 122 個文體特徵（E3）就和 15 萬維 TF-IDF（E2）**打平**。
- 特徵篩選**沒有幫助**（E4 → E5a −0.37 pp，不顯著；η² 篩選明顯更差）。
- 標點正規化：Char TF-IDF 輸入統一字形後 −0.41 pp（CI [−1.11, +0.26]，不顯著）；有文體特徵時差異更小。
- CP2 新增的 28 個特徵只在「只用文體」時有幫助（+1.22 pp）；在融合模型中沒有額外貢獻。

**圖**：`C_checkpoint2_feature_engineering/figures/`（消融長條圖）　**出處**：`results/experiment_summary.csv`、`improvement_comparisons.csv`

---

## 第 6 頁｜階段②：凍結 RoBERTa 也需要文體特徵

**標題**：凍結 RoBERTa 單獨使用和 TF-IDF 打平；加入文體特徵後同樣穩定提升 4.3 pp

| 條件 | BA | 相對 T0 |
|---|---|---|
| T0 凍結 roberta-base（mean pooling） | 0.3267 ± 0.0181 | — |
| **T1 ＋ 122 個文體特徵** | **0.3693 ± 0.0033** | **+4.26 pp，CI [+2.23, +6.26]，5/5 折** |
| T2 ＋ CP1 的 94 個特徵 | 0.3697 ± 0.0106 | +4.30 pp，5/5 折 |

- RoBERTa 選擇標準（看結果前固定）：tokenizer 保留 `’`／`'`、`—`／`-` 的差異、解碼可逆；0 篇需要截斷。
- 兩種完全不同的文字表示（稀疏 n-gram、深層語境向量）加上文體特徵都提升 4–5 pp → 文體特徵提供**兩者都沒有的資訊**。
- 提供者層級 BA 提升更多（0.549 → 0.600）：文體特徵主要修正「猜錯公司」。

**圖**：`C_transformer_fusion/figures/fig01_performance_T0_T1_T2.png`　**出處**：`C_transformer_fusion/results/`

---

## 第 7 頁｜階段③動機：兩個模型分數相同，但錯的地方不同

**標題**：TF-IDF＋文體（0.375）與 RoBERTa＋文體（0.369）分數相同，但只有 60% 的預測一致

- 差異 −0.56 pp，CI [−2.44, +1.30]，無法判定 → 兩者一樣好。
- 逐篇只有 59.6% 預測相同 → 錯誤可能互補 → 嘗試結合。
- 事前宣告（看結果前）：
  - **主要比較**：S1 → S5（LR Stacking 是否勝過較強的單一模型）
  - 次要比較 8 個（S3／S4 等），判讀時要考慮多重比較

---

## 第 8 頁｜階段③結果：主要假設未獲支持；最簡單的平均最好（但證據有限）

**標題**：Stacking 沒有可靠改善；等權重平均 +1.15 pp，但只是初步證據

| 方法 | BA（5 折平均 ± SD） | 相對 S1 | 判定 |
|---|---|---|---|
| S1 TF-IDF＋文體 | 0.3749 ± 0.0118 | — | — |
| S2 RoBERTa＋文體 | 0.3693 ± 0.0033 | −0.56 pp | 無法判定 |
| **S3 等權重平均** | **0.3863 ± 0.0084** | +1.15 pp，CI [+0.07, +2.30]，4/5 折 | 符合規則（次要比較）* |
| S4 加權平均（內層選 w） | 0.3867 ± 0.0135 | +1.18 pp，4/5 折 | 符合規則（次要比較）* |
| S5 LR Stacking | 0.3793 ± 0.0117 | +0.44 pp，CI [−1.08, +2.00]，3/5 折 | **主要比較：無法判定** |

\* **保守解讀**：CI 下界只比 0 多 0.07 pp；這是 8 個未校正的次要比較之一，單尾 bootstrap p ≈ 0.02，若用 Bonferroni（× 8）校正就**不顯著**。

**圖**：`C_stacking_ensemble/figures/fig03_comparisons_bootstrap_ci.png`

**講者備忘稿**：
> 我們事前宣告的主要假設是 Stacking 會勝過單一模型，這個假設沒有得到支持：只多 0.4 個百分點，信賴區間包含 0。反而最簡單的直接平均最好，多了 1.15 個百分點，5 折中有 4 折改善。但我們要誠實地說，這是 8 個次要比較之一，信賴區間下界幾乎貼著 0，校正多重比較後就不顯著，所以只能當作初步證據。

---

## 第 9 頁｜為什麼「學」組合方式反而比較差？

**標題**：資料少時少學一點比較穩：權重與 meta-classifier 都在追雜訊

- **防洩漏設計**：每個外層訓練集內再切 5 折，產生 OOF 機率；權重與 meta-classifier 只用這些 OOF 機率決定，外層驗證集只評分一次。
- S4 各折選出的權重 w = 0.70、0.35、0.55、0.45、0.30（平均 0.47 ≈ 等權重）→ S3 → S4 只有 +0.04 pp。
- S5 在內層資料上的 CV BA（0.352–0.365）**每一折都低於**直接平均（0.363–0.387）——不看外層結果就能預期它不會更好。
- 推論原因：內層模型只用 64% 資料訓練，機率分布與最終模型不同；meta-classifier 有 666 個參數，每類只有約 120 篇。

**圖**：`C_stacking_ensemble/figures/fig04_meta_decisions.png`

---

## 第 10 頁｜錯誤分析：還沒解決的是「同一家公司的相鄰版本」

**標題**：三個階段的改善都集中在跨公司錯誤；同家族版本混淆幾乎沒有改變

- 提供者層級 BA：E2 → E4 0.550 → 0.598、T0 → T1 0.549 → 0.600（加入文體特徵明顯提升）；S1 → S3 幾乎不變（0.598 → 0.602）。
- S1–S5 的錯誤中都有 52–54% 是**同一家公司內**猜錯版本（例：Gemini 3.6／3.7／3.8、GPT-5.6 luna／sol／terra、GLM 兩版）。
- S3 相對 S1 受益最多：gpt-5.6-luna、gpt-5.6-terra（+5.3 pp）、claude-opus-4-6、gpt-6-astra、kimi-k3（+4.0）；變差：gemini-3.6-flash（−3.3）、qwen3.8-max（−2.7）。
- 召回率最低的類別：claude-fable-5（0.14）、gpt-5.6-sol（0.19）、glm-5.3（0.20）。

**圖**：`C_stacking_ensemble/figures/fig07_per_class_recall.png` 或 `C_transformer_fusion/figures/fig06_confusion_delta_T1_minus_T0.png`

---

## 第 11 頁｜可信度：每個階段都做了相同的防洩漏與再現性檢查

**標題**：所有結果可重現、可追溯；標籤打亂後分數回到隨機水準

| 檢查 | CP2 | Transformer Fusion | Ensemble | 最終提交 |
|---|---|---|---|---|
| 依 prompt 分組、所有 fit 只用訓練折 | ✔ | ✔ | ✔（含內層 OOF） | ✔（只用 train.csv） |
| 改動驗證／測試資料後模型不變 | ✔ | ✔ | ✔ | ✔ |
| 標籤打亂 → BA ≈ 1/18 | ✔ | 0.048–0.056 | 0.045–0.059 | — |
| 再現性 | 決定性 | embedding 逐位元相同 | S1＝E4 逐篇相同；S2＝T1 | 提交流程重現 S3 OOF BA 0.3863 |
| 判定規則事前固定 | ✔ | ✔ | ✔（主要／次要比較分開） | 不依 Public LB 調整 |

- 所有階段在獨立資料夾進行，以 SHA-256 清單確認沒有覆蓋先前的結果。
- 不使用 `model`、`prompt_id`、`id` 作為特徵；`prompt_id` 只用於切分。

---

## 第 12 頁｜最終提交與結論

**標題**：提交 S3（等權重平均）；文體特徵是本專題最穩定的貢獻

**最終提交（`C_kaggle_submission/`）**
- 模型：S3 ＝ 0.5 × (TF-IDF＋文體＋LR) ＋ 0.5 × (凍結 RoBERTa＋文體＋融合分類頭)。
- 在 Kaggle Notebook 內以完整 `train.csv` 重新訓練；離線執行（附加資料集只含程式碼與公開的 roberta-base 權重，SHA-256 驗證）。
- 提交流程以 CP2 的 5 折重新執行，與先前實驗逐篇一致（機率差異 0，OOF BA 0.3863）；完整訓練集上 S1 選出 C = 10。
- 本機模擬 4,000 篇測試資料全程約 4 分鐘；程式內封鎖網路，0 次連線嘗試。
- Kaggle 分數：【提交後填入；只提交一次，不依 Public Leaderboard 調整】

**結論**
1. **文體特徵是最穩定的貢獻**：不論 TF-IDF 或凍結 RoBERTa，加入後都穩定提升 4–5 pp（5/5 折、CI 不含 0）。
2. 凍結 RoBERTa 不比 TF-IDF 好；兩者錯誤不同，直接平均有初步證據顯示更好（+1.15 pp），但校正多重比較後不顯著。
3. 事前宣告的 Stacking 假設**未獲支持**；在小資料下，學習組合權重沒有比直接平均好。
4. 主要剩下的問題是同一家公司相鄰版本的辨識。

**限制與下一步**
- 只有 150 個 prompt；CV 改善幅度與折間變異相近。
- 未做端到端 fine-tuning（實測完整對照需 4–6 小時；暫不優先）。
- 下一步：針對同家族版本設計特徵或階層式分類；以隱藏測試集分數檢驗 S3 是否真的優於 S1。

---

## 備用投影片（Q&A）

### 備用 A｜為什麼不做 fine-tuning？
- 實測每 epoch 1.6–2.6 分鐘，完整 5 折 × 3 seed 對照約 4–6.4 小時（`C_transformer_fusion/results/finetune_cost_benchmark.csv`）。
- 每折只有約 1,700 篇訓練資料，容易學到題目；目前主要錯誤（同家族版本）不一定能靠 fine-tuning 解決。

### 備用 B｜為什麼選 S3 而不是 S1？
- S3 是 CV 分數最高、**沒有額外參數**的方法（不需要在任何資料上調整權重）。
- 但證據有限：若隱藏測試集上 S3 沒有勝過 S1，也與 CV 的不確定性一致。我們只提交一次，不會依 Public Leaderboard 改模型。

### 備用 C｜運算成本
- 文體特徵 0.35–0.45 ms／篇；RoBERTa embedding 約 21 ms／篇（Apple M5 CPU）。
- 最終提交 Notebook（含以完整訓練集重新訓練與所有檢查）在本機模擬 4,000 篇測試資料：全程 232 秒（約 3.9 分鐘）、峰值記憶體 2.7 GB；Kaggle 限制 9 小時。Kaggle CPU 的實際時間尚未量測。

### 備用 D｜多重比較怎麼處理？
- 每個階段事前指定一個主要比較；其餘標為次要比較並報告未校正的 CI。
- Ensemble 階段：主要比較（S1 → S5）無法判定；次要比較中 S1 → S3 的 p ≈ 0.02，Bonferroni（× 8）後不顯著。

---

## 附錄：數字出處

| 頁 | 檔案 |
|---|---|
| 3 | `C_stylometric_analysis/research_findings.md`、`results/` |
| 4–5 | `C_checkpoint2_feature_engineering/results/experiment_summary.csv`、`improvement_comparisons.csv`、`cost_benchmark.csv` |
| 6 | `C_transformer_fusion/results/performance_summary.csv`、`comparisons.csv` |
| 7–10 | `C_stacking_ensemble/results/performance_summary.csv`、`comparisons.csv`、`meta_decisions_per_fold.csv`、`error_structure.csv`、`per_class_recall.csv` |
| 11 | 各資料夾 `results/leakage_checks.json`；`C_kaggle_submission/results/pipeline_reproduction.json` |
| 12 | `C_kaggle_submission/results/` |
