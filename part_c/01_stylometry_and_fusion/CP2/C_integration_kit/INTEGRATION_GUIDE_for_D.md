# 文體特徵整合說明（給 D 組）

**提供者**：C｜沈品沅　**套件**：`stylo_kit` 1.0.0（特徵定義版本 2.0.0，與 Checkpoint 2 相同）
**目的**：讓 D 組不用理解 C 的分析程式，就能把 119 維文體向量接到自己的 Transformer 模型上，並用和 CP2 完全相同的切分與指標做對照實驗。

> 我還沒有拿到 D 組的模型程式，所以這份套件**不假設任何模型架構**：只要求 D 組的模型能輸出一個「整篇文章」的向量（B × d），或是一個回傳 hidden states 的 encoder。所有範例都用隨機張量或假的 tiny encoder 驗證流程，**沒有任何 Transformer 實驗結果**。

---

> CP3 整理時已移除 `examples/`（給 D 組的使用範例，不屬於實驗本身）；需要時可從 git 歷史取回：`git show cc62234:part_c/C_integration_kit/examples/<檔名>`。

## 1. 五分鐘上手

```bash
cd part_c/01_stylometry_and_fusion/CP2/C_integration_kit
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt              # numpy／pandas／scikit-learn／nltk
.venv/bin/pip install -r requirements-torch.txt        # 只有融合模型與實驗執行器需要 PyTorch
.venv/bin/python -m pytest -q tests                    # 29 個測試；沒有競賽資料時，相關測試會自動 skip
.venv/bin/python examples/01_extract_features.py       # 原始文章 → 文體向量
```

在自己的專案中使用：`pip install -e /path/to/C_integration_kit`，或把 `stylo_kit/` 整個資料夾複製過去（Punkt 模型已在裡面）。

---

## 2. API 一覽

### 2.1 文章 → 文體向量

```python
from stylo_kit import extract_raw, StyloFeaturizer

raw = extract_raw(texts)                      # 無狀態：DataFrame (N, 122)，可以事先對全部文章算一次
fz = StyloFeaturizer().fit(raw.iloc[train_idx])   # ⚠ 只用訓練折
S_train = fz.transform(raw.iloc[train_idx])   # np.float32 (n_train, fz.n_features_out_)
S_val   = fz.transform(raw.iloc[val_idx])
fz.save_json("fold0_featurizer.json")         # 推論時 StyloFeaturizer.load_json(...)
```

| 項目 | 說明 |
|---|---|
| 輸入 | 原始文章字串（**不要先做任何清理或 Unicode 正規化**），或 `extract_raw` 的輸出 |
| 輸出維度 | `fz.n_features_out_`。本資料每一折都是 **119**（122 個特徵，3 個名目特徵展開成 one-hot，再移除 12 個常數欄）；請讀屬性，不要寫死 |
| 數值 | 以訓練折平均／標準差標準化，截斷在 ±5；float32 |
| 速度 | 約 0.35 ms／篇（Apple M5 單核心）；4,000 篇約 1.4 秒 |
| 無法計算的文章 | 沒有任何英數字詞的文章會發出警告，並以 0 向量（＝訓練折平均）代替，不會中斷 |
| 欄位名稱 | `fz.get_feature_names_out()`；特徵定義見 `stylo_kit.FEATURE_GROUPS`、CP2 的 `feature_definitions_cp2.csv` |
| `feature_set` | `"all"`（122 個，預設）或 `"cp1"`（94 個；CP2 顯示融合時兩者效果相同，且 cp1 較快） |

### 2.2 切分（與 CP2 相同）

```python
from stylo_kit.cv import make_outer_folds, iter_fold_splits
fold = make_outer_folds(df.prompt_id)          # 與 CP2 results/folds.csv 逐篇相同（測試已驗證）
for split in iter_fold_splits(df.prompt_id, fold):
    split.train_idx   # 外層訓練集：fit featurizer、訓練模型
    split.fit_idx     # 其中實際更新權重的部分（約 80% prompt）
    split.es_idx      # 其中用來 early stopping／選 epoch 的部分（約 20% prompt）
    split.val_idx     # 外層驗證集：只能在最後預測一次
```

### 2.3 PyTorch 融合分類頭

```python
from stylo_kit.torch_fusion import FusionHead, EncoderStyloClassifier

# A. D 組自己產生 pooled 向量 emb (B, d)：
head_T0 = FusionHead(emb_dim=d, n_classes=18, mode="none")                       # Transformer only
head_T1 = FusionHead(emb_dim=d, n_classes=18, stylo_dim=fz.n_features_out_, mode="concat")
logits = head_T1(emb, stylo_batch)

# B. 或用通用包裝（encoder 只需回傳 .last_hidden_state / tuple / tensor）：
model = EncoderStyloClassifier(encoder, head_T1, pooling="last")   # "mean"／"cls"／"last"（支援左右 padding）
logits = model(input_ids, attention_mask, stylo=stylo_batch)
```

架構：`LayerNorm(emb)` ⊕ `GELU(Linear(stylo → 64))` → Dropout → `Linear(→ 18)`。`mode="gated"` 會用 embedding 產生 0–1 的權重，調整每個文體維度的影響。`modality_dropout` 可以在訓練時隨機關掉文體分支（預設 0）。

### 2.4 結果收集與比較（與 CP2 同格式）

```python
from stylo_kit.metrics import ResultCollector, encode_labels, decode_labels, MODEL_ORDER
rc = ResultCollector(y=df.model, groups=df.prompt_id)
rc.add("T0_transformer", fold=split.fold, val_idx=split.val_idx, y_pred=pred_model_names)
rc.summary(); rc.compare("T0_transformer", "T1_transformer_stylo")   # 各折差異、改善折數、bootstrap 95% CI
```

類別編號請一律用 `encode_labels`／`decode_labels`（固定順序 `MODEL_ORDER`），避免不同程式的類別順序不一致。

---

## 3. 對照實驗怎麼跑

完整設計（假設、判定規則、報告模板）見 `EXPERIMENT_DESIGN_transformer_vs_stylo.md`。

### 3.1 情況 A：D 組可以產生固定的文章向量（建議先做）
1. D 組對 `train.csv` 的 2,699 篇產生 `embeddings.npy`（N × d）與 `ids.csv`（一欄 `id`，與列對應）。
2. 執行：
   ```bash
   .venv/bin/python examples/04_compare_transformer_vs_stylo.py \
       --embeddings path/to/embeddings.npy --ids path/to/ids.csv --out runs/<模型名稱>
   ```
3. 輸出：`fold_metrics_ensemble.csv`、`fold_metrics_all_seeds.csv`、`summary.csv`、`comparison_vs_T0.csv`、`oof_predictions.csv`、`run_config.json`。
4. 想先確認流程：`--smoke`（合成隨機 embedding，不寫檔；T0 應接近隨機 1/18，這也是一個簡單的防洩漏檢查）。

### 3.2 情況 B：端到端 fine-tuning（例如 LoRA）
從 `examples/05_finetune_template.py` 開始，只替換三個標示「D 組替換」的函式（`build_encoder`、`tokenize`、`HP`）。模板已處理好：每折 fit featurizer、early stopping 只看 `es_idx`、T0／T1 共用 seed 與超參數，以及結果收集。`--smoke` 會用假的 tiny encoder 確認流程可以執行。

---

## 4. 必須遵守的規則（防止 Data Leakage）

| ✅ 要做 | ❌ 不要做 |
|---|---|
| 每個外層 fold 重新 `StyloFeaturizer().fit(train_idx)` | 用全部 2,699 篇 fit 一次再切 fold |
| early stopping／選 epoch／選學習率只看 `es_idx` | 看外層驗證集（`val_idx`）的分數決定任何事情 |
| T0 與 T1 用相同 seed、相同超參數、相同 epoch 上限 | 只對 T1 調參，或只報最好的 seed |
| encoder 若在本資料上 fine-tune，就每個 fold 重新訓練 | 用「已經在全部訓練資料上 fine-tune 過」的模型產生 embedding 再做 CV |
| 使用 `make_outer_folds`（與 CP2 相同的 5 折） | 自己用不同的 seed 或 StratifiedKFold 重新切 |
| 原始文字直接送進 `extract_raw` | 先做 Unicode 正規化、去標點、轉小寫 |
| 所有條件、所有 fold 都報告（包含變差的） | 只報有改善的結果 |

C 已用同樣標準稽核過 CP2 的程式（`LEAKAGE_AUDIT.md`）；D 的實驗也建議跑一次「標籤打亂」檢查：打亂 `y` 後 BA 應接近 0.056。

---

## 5. Kaggle 提交時的用法

```python
import sys; sys.path.insert(0, "/kaggle/input/<上傳的 stylo-kit 資料集>")
from stylo_kit import StyloFeaturizer
fz = StyloFeaturizer.load_json("/kaggle/input/<...>/full_train_featurizer.json")   # 用全部訓練資料 fit 的參數
S_test = fz.transform(test_df.text)                # 只需要 text；Punkt 模型已內附，不需要網路
```
- `full_train_featurizer.json` 由 `examples/02_fold_safe_vectors.py` 產生（只用於最終推論，**不能**用於 CV）。
- 若 Punkt 模型放在其他位置：`stylo_kit.set_nltk_dir("/kaggle/input/.../nltk_data")`。
- 依賴：numpy、pandas、scikit-learn、nltk（Kaggle 環境預設都有）；`torch_fusion` 另外需要 torch。

---

## 6. 建議 D 組先確認的一件事：tokenizer 是否保留字形

CP2 發現 `’` vs `'`、`—` 的字形是最重要的文體線索。如果 D 的 tokenizer 會把它們變成相同的 token，Transformer 就完全看不到這些資訊，文體特徵可能更有幫助。

```python
tok = <D 組的 tokenizer>
for a, b in [("don't", "don’t"), ("a-b", "a—b"), ('"x"', "“x”")]:
    print(a, b, tok(a)["input_ids"] == tok(b)["input_ids"])   # True 代表字形資訊被抹掉
```

---

## 7. 已知限制

- 文體特徵主要區分**提供者**；同家族版本（Gemini 3.6／3.7／3.8、GPT-5.6 三版、GLM 兩版）在 CP2 仍然高度混淆。
- 隱藏測試集若改變字形處理方式，文體區塊中最重要的群組可能失效（無法事先驗證）。
- 本套件只在 macOS（Apple M5、Python 3.12、torch 2.15.0、CPU）上測試；GPU 上的數值可能有微小差異。

---

## 8. 檔案導覽

| 路徑 | 內容 |
|---|---|
| `stylo_kit/features.py` | 122 個文體特徵的定義（與 CP2 逐行相同） |
| `stylo_kit/featurizer.py` | `extract_raw`、`StyloFeaturizer`（fold-safe 標準化，JSON 存取） |
| `stylo_kit/cv.py` | `make_outer_folds`、`iter_fold_splits`、`early_stopping_split` |
| `stylo_kit/metrics.py` | 指標、`ResultCollector`、prompt bootstrap |
| `stylo_kit/torch_fusion.py` | `FusionHead`、`EncoderStyloClassifier`、`pool_hidden` |
| `stylo_kit/experiment.py` | 凍結 embedding 對照實驗執行器 |
| `tests/` | 29 個 pytest 測試 |
| `LEAKAGE_AUDIT.md` | CP2 程式的防洩漏稽核結果 |
| `EXPERIMENT_DESIGN_transformer_vs_stylo.md` | 對照實驗設計與結果模板 |

有問題請找 C（沈品沅）。
