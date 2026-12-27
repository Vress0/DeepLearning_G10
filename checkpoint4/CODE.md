# Checkpoint 4 程式與重現範圍

[研究結果與架構圖](README.md) · [Kaggle 公開程式](https://www.kaggle.com/code/shenryan/g10-name-that-llm-checkpoint-4-source) · [來源與授權](NOTICE.md)

## 先核對結果

在完整的 GitHub 分支根目錄，以 Python 3.12 執行下列命令。只使用標準函式庫，不需登入、連網或 GPU。

    python3 -B check_results.py

程式讀取已封存的分折與彙總結果，檢查 21 組逐折指標、S3 混淆矩陣、C＋D 融合差值、文長分組、V12 逐類增量及 V13 的驗證版本。公榜數字取自封存紀錄。這項測試不會重訓或提交模型。

具有逐篇折外機率檔使用權的組員，可在本機將該檔放到已忽略的路徑 `evidence/ensemble_probabilities.csv`。相同命令會額外重算 D2 和 D54 共 12 種混合設定，並執行 [team_analysis.py](../team_analysis.py)。公開分支僅新增彙總表。另見 [C＋D 對照程式](../output/PartCD/compare_oof.py)。

## 研究與推論入口

| 版本 | Notebook | 主要差異 |
|---|---|---|
| V10 v2 | [Multidepth](../part_c/02_advanced_research/07_private_validation/package/g10_v10.ipynb) | 三個骨幹與多層表示，依當批 ID 輸出 |
| V11 | [Paired Readers](../part_c/02_advanced_research/08_v11/package-paired-readers/v11.ipynb) | 三路初判與 GLM 候選複核 |
| V12 | [Paired Hybrid](../part_c/02_advanced_research/09_v12/package-paired-hybrid/v12.ipynb) | PB115 與 V11 回退 |
| V12 | [K Contrast](../part_c/02_advanced_research/09_v12/package-k-contrast/v12.ipynb) | Kimi 與 Qwen 對照，首次 0.716 |
| V13 | [Flash Syntax](../part_c/02_advanced_research/10_v13/package-flash-syntax/v13.ipynb) | 同題 Flash 比較，公榜 0.716 |
| V13 實驗 | [Context Guard](../part_c/02_advanced_research/10_v13/package-context-exact/v13.ipynb) | 僅作研究，未正式提交 |

[檔案清單](SOURCE_FILES.txt)列出本次交付的 54 個程式檔及補入的 42 個相依模組。早期流程與輸入格式可參閱[進階研究目錄](../part_c/02_advanced_research/README.md)。個別研究腳本依賴當時的工作目錄、套件與實驗快取，歷史建置與驗收腳本還會檢查當時的私有檔案或雜湊。

## 推論需要的資源

各本 Notebook 旁的 `public-inputs.json` 列出當時的公開輸入。原始執行環境是 Kaggle 斷網 GPU。完整重跑另需依規則取得競賽資料、對應權重與本組私有的離線套件及文字分類頭。請勿把公開副本視為可直接提交的成品。

公開副本從環境變數 `G10_HEADS` 指定的目錄讀入自行訓練的參數，預設路徑是 `/kaggle/input/g10-heads`。欄位及排列須與同版訓練程式相符。

| 使用範圍 | 檔案及欄位 | 相關程式 |
|---|---|---|
| V12 K Contrast 與兩本 V13 | `k_coef.json`，mu、sd、w、b，23 項特徵 | [Kimi 參考模型](../part_c/02_advanced_research/09_v12/kbridge12.py) |
| V13 Flash Syntax | `axis.npz`，mu、sd、w | [多層投影](../part_c/02_advanced_research/10_v13/packed13.py) |
| V13 Flash Syntax | `syntax.npz`，vocab、idf、coef、off | [句法分類](../part_c/02_advanced_research/10_v13/syntax13.py) |

公開版保留模型邏輯與來源註記，移除了執行輸出、私有掛載設定和內嵌訓練參數。分數對應歷史原版。本次只驗證公開版程式結構、外部參數讀取和離線統計。
