# C_integration_kit — 文體特徵 × Transformer 模型整合準備

C 組（沈品沅）的模型整合階段。Checkpoint 2 已證明文體特徵與 TF-IDF 互補；本資料夾把成果整理成 D 組可以直接使用的獨立套件，並準備好「Transformer vs. Transformer + 文體特徵」的對照實驗。

- **獨立目錄**：沒有修改 Checkpoint 1、Checkpoint 2 或其他組員的任何檔案（以 SHA-256 清單比對，見下方「完整性」）。
- **沒有重跑已完成的實驗**：CP2 的結果原封不動；本階段只新增稽核檢查。
- **沒有 Transformer 實驗結果**：目前還沒有 D 組的模型程式，所以只完成介面、範例與測試；所有範例都使用隨機張量或假的 tiny encoder，畫面上的分數**不是實驗結果**，也不寫入任何結果檔。

## 交付內容

| 項目 | 檔案 |
|---|---|
| 1. 防洩漏稽核（CP2 程式） | `LEAKAGE_AUDIT.md`、`audit/audit_cp2_leakage.py`、`audit/audit_results/` |
| 2. 獨立模組 | `stylo_kit/`（可 `pip install`；Punkt 模型內附，離線可用） |
| 3. API 範例 | `examples/01_extract_features.py`、`examples/02_fold_safe_vectors.py` |
| 4. PyTorch 融合架構範例 | `stylo_kit/torch_fusion.py`、`examples/03_torch_fusion_demo.py` |
| 5. 對照實驗設計與執行器 | `EXPERIMENT_DESIGN_transformer_vs_stylo.md`、`stylo_kit/experiment.py`、`examples/04_compare_transformer_vs_stylo.py`、`examples/05_finetune_template.py` |
| 6. 給 D 組的整合說明 | `INTEGRATION_GUIDE_for_D.md` |
| 測試 | `tests/`（29 個 pytest 測試） |
| 已產生的每折文體向量（由 `examples/02` 產生；競賽資料衍生，勿公開） | `outputs/stylo_vectors/`：`fold{0-4}_stylo.npz`、`fold{0-4}_featurizer.json`、`full_train_featurizer.json`（只用於最終推論）、`raw_stylo_features.csv` |

## 快速開始

```bash
cd FinalProject/C_integration_kit
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-torch.txt
.venv/bin/python -m pytest -q tests                        # 29 passed（約 10 秒）
.venv/bin/python examples/01_extract_features.py
.venv/bin/python examples/04_compare_transformer_vs_stylo.py --smoke   # 流程測試，不寫檔
```

稽核程式要用 CP2 的環境執行（套件版本與正式實驗相同），而且不會在 CP2 資料夾留下任何檔案：

```bash
PYTHONDONTWRITEBYTECODE=1 ../C_stylometric_analysis/.venv/bin/python audit/audit_cp2_leakage.py   # 約 4 分鐘
```

## 驗證過的事項

| 檢查 | 結果 |
|---|---|
| `stylo_kit` 的 122 個特徵 vs. CP2 `document_features_cp2.csv`（2,699 篇） | 最大差異 < 1e-9 |
| `StyloFeaturizer` vs. CP2 實驗中的 `StyloBlock`（fold 0） | 欄位相同、數值相同（< 1e-5，float32） |
| `make_outer_folds` vs. CP2 `results/folds.csv` | 逐篇相同 |
| 從 wheel 安裝到其他資料夾執行 | 使用內附 Punkt 模型、self-test 通過 |
| 對照實驗執行器：外層驗證集與 early-stopping 集依 prompt 分開；featurizer 只用訓練折 fit；CPU 上結果可重現 | 測試通過 |

## 環境

Python 3.12.13、numpy 2.5.5、pandas 3.1.1、scipy 1.18.1、scikit-learn 1.9.1、nltk 3.10.4、torch 2.15.0、pytest 9.2.0；macOS（Apple M5）。`.venv/`、`outputs/`、`runs/` 不需要上傳（已列入 `.gitignore`）。`outputs/` 與 `runs/` 的內容由競賽資料衍生，請勿公開上傳。

## 完整性

本階段開始前，對 `C_stylometric_analysis/`、`C_checkpoint2_feature_engineering/`、`name-that-llm/`（不含 `.venv`）共 300 個檔案記錄 SHA-256；完成後再比對一次，全部相同。
