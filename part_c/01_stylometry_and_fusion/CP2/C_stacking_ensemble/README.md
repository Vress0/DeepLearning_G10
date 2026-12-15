# C_stacking_ensemble — TF-IDF＋文體 × RoBERTa＋文體 的 Soft Voting 與 Stacking

C 組（沈品沅）。檢驗兩個強度相近、但只有 60% 預測一致的模型，結合後能否超越單一模型。本階段**沒有**進行端到端 fine-tuning。

- **獨立目錄**：沒有修改 Checkpoint 1、Checkpoint 2、Integration Kit、Transformer fusion 的實驗結果或原始資料（以 SHA-256 清單驗證，見「完整性」）。
- **沒有重跑已完成的實驗**：S1 只為了取得機率而依 CP2 設定重新 fit（預測與 CP2 E4 逐篇相同）；S2 直接使用 Transformer fusion 的凍結 embedding，結果與 T1 已存機率完全相同。
- **外層驗證集不參與任何選擇**：S4 的權重與 S5 的 meta-classifier 只用外層訓練集內的內層 OOF 機率決定。
- 所有數字來自實際執行；包含沒有改善的比較。

## 主要結果（5-Fold GroupKFold，與 CP2 相同切分）

| 方法 | Balanced Accuracy | Macro F1 | 相對 S1 |
|---|---|---|---|
| S1 TF-IDF＋文體（＝CP2 E4） | 0.3749 ± 0.0118 | 0.3640 ± 0.0133 | — |
| S2 RoBERTa＋文體（＝T1） | 0.3693 ± 0.0033 | 0.3588 ± 0.0059 | −0.56 pp，CI [−2.44, +1.30]，無法判定 |
| **S3 等權重 Soft Voting** | **0.3863 ± 0.0084** | **0.3750 ± 0.0094** | **+1.15 pp，CI [+0.07, +2.30]，4/5 折 → 可靠改善（次要比較）** |
| S4 加權 Soft Voting | 0.3867 ± 0.0135 | 0.3751 ± 0.0147 | +1.18 pp，CI [+0.07, +2.30]，4/5 折 → 可靠改善（次要比較） |
| S5 Stacking（LR meta-classifier） | 0.3793 ± 0.0117 | 0.3641 ± 0.0124 | +0.44 pp，CI [−1.08, +2.00]，3/5 折 → **無法判定（主要比較）** |

結論：事前宣告的主要比較（S1 → S5）沒有可靠改善；最簡單的等權重平均最好，但證據強度有限（8 個次要比較未校正）。詳見 `report_stacking.md`。

## 檔案

| 檔案 | 內容 |
|---|---|
| `stacking_ensemble.ipynb` | 主 Notebook（已執行） |
| `stacking.py` | 巢狀切分、基底模型、S3–S5 |
| `plots_stack.py` | 圖表（其餘沿用 `../C_transformer_fusion/plots.py`） |
| `report_stacking.md` | 繁體中文實驗報告 |
| `slide_content_stacking.md` | 可直接加入簡報的 2 頁內容＋Q&A |
| `results/` | 分數、比較、meta 層選擇、錯誤分析、防洩漏、成本、`run_config.json` |
| `figures/` | fig01–fig07（300 DPI PNG） |

`results/oof_predictions.csv` 與 `results/oof_proba_*.npy` 由競賽資料衍生，已列入 `.gitignore`，請勿公開。

## 重現步驟（macOS，CPU 即可）

```bash
cd part_c/01_stylometry_and_fusion/CP2/C_stacking_ensemble
# 使用 Transformer fusion 的虛擬環境（套件版本見 ../C_transformer_fusion/requirements.txt）
# 需要同層的 ../C_checkpoint2_feature_engineering、../C_integration_kit、
#           ../C_transformer_fusion（embeddings/、results/oof_proba_T1_*.npy、plots.py）、../../../name-that-llm/train.csv
PYTHONDONTWRITEBYTECODE=1 ../C_transformer_fusion/.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    stacking_ensemble.ipynb --ExecutePreprocessor.timeout=7200
```

Apple M5（10 核心）上約 7 分鐘（其中標籤打亂檢查約 2 分鐘）。`ST_SMOKE=1 ST_SMOKE_DIR=<資料夾>` 是開發用的流程測試（S2 只用 1 seed、3 epoch，輸出到其他資料夾），正式結果沒有使用。

環境：Python 3.12.13、scikit-learn 1.9.1、torch 2.15.0、numpy 2.5.5、pandas 3.1.1；全部在 CPU 上執行。

## 完整性

- 執行前對 `C_stylometric_analysis/`、`C_checkpoint2_feature_engineering/`、`C_integration_kit/`、`C_transformer_fusion/`、`name-that-llm/` 共 396 個檔案建立 SHA-256 清單；執行後逐一比對，實驗相關檔案全部相同（唯一的差異是在 `C_transformer_fusion/` 的報告與簡報檔**末尾新增**指向本實驗的段落，既有內容未改動）。
- 其他資料夾沒有產生 `__pycache__`（以 `PYTHONDONTWRITEBYTECODE=1` 與 `sys.dont_write_bytecode` 防止）。
- `train.csv` MD5 在 Notebook 執行前後一致（61f581c1bdd4664d588a7c23c413ba0a）。
