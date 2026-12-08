# C_transformer_fusion — 凍結 Transformer Embedding × 文體特徵融合（Checkpoint 2 延伸）

C 組（沈品沅）在沒有等待 D 組模型的情況下，獨立驗證手工文體特徵能否補充 Transformer embedding。

- **獨立目錄**：沒有修改 Checkpoint 1、Checkpoint 2、Integration Kit 或原始資料（以 SHA-256 清單與修改時間驗證，見「完整性」）。
- **重用 Integration Kit**：`StyloFeaturizer`、`FusionHead`、`train_head`、`iter_fold_splits`、`ResultCollector`（唯讀 import，沒有在該資料夾寫入任何檔案）。
- **沒有重跑 TF-IDF 實驗**：E2／E4 直接讀取 CP2 的結果檔。
- 所有數字來自實際執行；包含沒有改善的比較。

## 主要結果（5-Fold GroupKFold，與 CP2 相同切分；3 seed ensemble）

| 條件 | Balanced Accuracy | Macro F1 | 相對 T0 |
|---|---|---|---|
| T0 凍結 RoBERTa | 0.3267 ± 0.0181 | 0.3164 ± 0.0169 | — |
| **T1 ＋ 122 個文體特徵** | **0.3693 ± 0.0033** | 0.3588 ± 0.0059 | **+4.26 pp，95% CI [+2.23, +6.26]，5/5 折 → 可靠改善** |
| T2 ＋ 94 個文體特徵 | 0.3697 ± 0.0106 | 0.3614 ± 0.0102 | +4.30 pp，CI [+2.41, +6.22]，5/5 折 |
| 參考 CP2 E2 Word + Char TF-IDF | 0.3263 ± 0.0097 | 0.3168 ± 0.0095 | — |
| 參考 CP2 E4 Word + Char + 文體 | 0.3749 ± 0.0118 | 0.3640 ± 0.0133 | — |

## 檔案

| 檔案 | 內容 |
|---|---|
| `transformer_fusion.ipynb` | 主 Notebook（已執行；硬體檢查 → tokenizer 檢查 → 凍結 embedding → T0／T1／T2 → 比較 → 錯誤分析 → 防洩漏 → 成本） |
| `tf_fusion.py` | embedding 擷取、tokenizer 檢查、權重指紋、多條件執行器（重用 Integration Kit） |
| `plots.py` | 圖表 |
| `benchmark_finetune_cost.py` | 端到端 fine-tuning 時間量測（隨機 token，只測速度） |
| `report_transformer_fusion.md` | 繁體中文實驗報告 |
| `slide_content_transformer_fusion.md` | 可直接加入 CP2 簡報的 2 頁內容＋Q&A 備用 |
| `results/` | 分數、比較、混淆矩陣、錯誤分析、防洩漏、成本、`run_config.json` |
| `figures/` | fig01–fig07（300 DPI PNG） |
| `embeddings/` | 凍結 RoBERTa embedding（由競賽資料衍生，勿公開；已列入 `.gitignore`） |

## 重現步驟（macOS，CPU 即可）

```bash
cd FinalProject/C_transformer_fusion
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# 需要同層的 ../C_integration_kit、../C_checkpoint2_feature_engineering/results、../name-that-llm/train.csv
# 第一次執行會從 Hugging Face 下載 roberta-base（revision e2da8e2f…，約 500 MB）
.venv/bin/jupyter nbconvert --to notebook --execute --inplace transformer_fusion.ipynb --ExecutePreprocessor.timeout=7200
.venv/bin/python benchmark_finetune_cost.py      # 選用：fine-tuning 時間量測（需要 MPS 或 GPU）
```

Apple M5 上整份 Notebook 約 4 分鐘。`TF_SMOKE=1 TF_SMOKE_DIR=<資料夾>` 是開發用的流程測試（1 seed、3 epoch、輸出到其他資料夾），正式結果沒有使用。

環境：Python 3.12.13、torch 2.15.0、transformers 5.27.0、tokenizers 0.23.3、scikit-learn 1.9.1、numpy 2.5.5、pandas 3.1.1；Apple M5（10 核心）、24 GB；embedding 與分類頭都在 CPU 上執行（為了可重現性）。完整設定見 `results/run_config.json`。

## 完整性

- `C_stylometric_analysis/`、`C_checkpoint2_feature_engineering/`、`name-that-llm/` 共 300 個檔案的 SHA-256 與先前快照完全相同。
- `C_integration_kit/` 在本實驗開始（2026-12-08 12:48）之後沒有任何檔案被修改，也沒有產生 `__pycache__`。
- `train.csv` MD5 在 Notebook 執行前後一致。
