# G10｜S3 後續實驗與 Kaggle 公開方案分析

[依研究主題閱讀](README.md) · [安裝與重現](#重現)

手動執行各節的 Python 指令時，請先在 `part_c/02_advanced_research` 執行 `. ./shared/env.sh`。

[最後一輪五折結果](05_generalization_analysis/reports/NEXT_STEPS.md)已收齊。V9 Word 加 20% LoRA 的本機 BA 為 63.75%，比原版高 0.74 個百分點，95% 差值區間包含零。[Kaggle 公開成績](06_kaggle_submission/reports/V9_KAGGLE.md)從 V9 Word 的 0.464 提高至融合版的 **0.477**，比第一版 S3 高 10.3 個百分點。[兩筆回執](05_generalization_analysis/results/v9_kaggle_receipts.csv)列出提交編號與查核時間。

其他結果請看 [組長的 ModernBERT 試跑和 Mac 權重比較](05_generalization_analysis/reports/OWNER.md)、[V9 實驗](05_generalization_analysis/reports/V9.md)、[研究報告](05_generalization_analysis/reports/EXPERIMENT_REPORT.md) 和 [Mac M5、Qwen 7B 與 V8 驗證](03_clustering_matching/reports/MAC_M5.md)。融合版比先前最佳的 V5（0.473）多 0.4 個百分點。兩份 V9 候選已完成本機五折快速模擬。V9 Word 另通過[第 0 折完整重跑](05_generalization_analysis/results/v9word_full_fold0.csv)。

2026-12-15（台灣時間）。這是 CP3 之後的探索實驗。原本的 S3、提交規則與正式成績均維持原樣。[Kaggle 公開榜](https://www.kaggle.com/competitions/name-that-llm/leaderboard) 的查榜紀錄如下，名次會隨參賽隊伍及提交結果變動。

| 版本 | 本地五折 BA | 公開榜 BA | 查榜時名次 |
|---|---:|---:|---:|
| CP3 S3 | 38.52% | 0.374 | 7,549 / 9,541 |
| [G10 External Soft V2](https://www.kaggle.com/code/shenryan/g10-external-soft-v2?scriptVersionId=382903764) | 51.45% | 0.420 | 7,044 / 9,551 |
| [G10 V3 校正版](06_kaggle_submission/notebooks/g10_v3_calibrated.ipynb) | 54.12% | 尚未提交 | — |
| [G10 V4 同題文體比較](06_kaggle_submission/notebooks/g10_v4_relative.ipynb) | 59.97% | [0.472](https://www.kaggle.com/competitions/name-that-llm/submissions) | 6,645 / 9,552 |
| [G10 V5 新增 Qwen 特徵](06_kaggle_submission/notebooks/g10_v5_qwen.ipynb) | 60.97% | [0.473](https://www.kaggle.com/code/shenryan/g10-v5-qwen-relative?scriptVersionId=382952720) | 6,665 |
| [G10 V7 雙分群](06_kaggle_submission/notebooks/g10_v7_consensus.ipynb) | 61.34% | 尚未提交 | — |
| [G10 V8 雙分群與軟性匹配](06_kaggle_submission/notebooks/g10_v8_matching.ipynb) | 63.57% | [0.464](https://www.kaggle.com/code/shenryan/g10-v8-dual-soft-matching) | — |
| [V9 Word 訓練折 IDF 與軟匹配](06_kaggle_submission/notebooks/g10_v9_word.ipynb) | 63.01% | [0.464](https://www.kaggle.com/code/shenryan/g10-v9-word?scriptVersionId=383140115) | — |
| [V9 Word 和五折 LoRA](06_kaggle_submission/notebooks/g10_v9_word_lora.ipynb) | 63.75% | [0.477](https://www.kaggle.com/code/shenryan/g10-v9-word-lora?scriptVersionId=383140878) | — |
| [V9 詞彙和字元交叉確認](06_kaggle_submission/notebooks/g10_v9_agreement.ipynb) | 62.31% | 尚未提交 | — |

V2 在公開榜提升 4.6 個百分點，兩次查榜相差 505 名。本地與公開榜相差 9.45 個百分點。V2 同時加入外部語料及同題調整，單靠這次提交無法拆出各自對公開榜的影響。

## V5 公開榜與本機驗證

V5 的公開分數為 0.473，比 V4 多 0.001。兩次查榜時間不同，不能直接從分數差推論名次變化。

### 組長實驗，Qwen2.5-7B 凍結特徵

在私人 Colab 使用 [g10_owner_qwen7b.ipynb](02_qwen_features/notebooks/g10_owner_qwen7b.ipynb)，建議選 A100，依提示上傳本機 `local/g10_texts.csv`。首次只試跑 64 篇。確認剩餘用量和耗時後，只把最後一格的 `RUN_FULL` 改為 `True` 並執行該格，下載 `g10_Qwen7B.csv` 後中斷並刪除執行階段。執行 `python 02_qwen_features/evaluation/evaluate_team.py ~/Downloads/g10_Qwen7B.csv` 可在同一套五折切分比較原始 V5、7B 取代 1.5B、7B 與 1.5B 合併。此任務無須等待 A、B，也無須 V6 權重。

V4 在公開榜比 V2 高 5.2 個百分點，查榜時前進 399 名。V4 本地與公開榜相差 12.77 個百分點。V5 使用 Colab 匯出的 2,699 筆特徵（檔案 SHA-256 為 `105d432d31d8c73d64ecf95f18018e6617a00a907ead9163b10c761120ba9384`）。核對訓練文章、ID、輸入雜湊及數值後，沿用相同 CP3 題目切分。110 筆條件組合的 V4 分數均重現原始紀錄。

| 五折平均 Balanced Accuracy | V4 | V5 | 變化（百分點） |
|---|---:|---:|---:|
| 逐篇判斷 | 48.71% | 48.86% | +0.15 |
| 同題比較，完整驗證折 | 59.97% | 60.97% | +1.00 |
| 同題比較，每題留 5 篇 | 51.55% | 52.38% | +0.83 |
| 同題比較，模型數量不均 | 55.08% | 56.33% | +1.25 |

[完整驗證折](02_qwen_features/results/v5_folds.csv) 有四折提高、一折持平。[逐類結果](02_qwen_features/results/v5_recall.csv) 中，V5 改對 81 篇、改錯 54 篇，淨增加 27 篇。Claude Fable 5 召回率由 24.16% 提升至 32.89%，GPT 5.6 Sol 則由 40.00% 降至 37.33%。[合併折外預測後按題目配對重抽 2,000 次](02_qwen_features/results/v5_comparison.csv)，同題模式差值的 95% 區間為 +0.08 至 +1.86 個百分點，逐篇模式為 −0.44 至 +0.74。區間只描述既有預測的抽樣變異，無法推算隱藏測試集的分數。

[Colab Notebook](02_qwen_features/notebooks/g10_v5_colab.ipynb) 只做特徵擷取。選擇 [Qwen2.5-1.5B 基礎模型](https://huggingface.co/Qwen/Qwen2.5-1.5B) 作為共同參考模型。全程凍結權重，每篇量測最多前 512 個 token 的下一詞預測難度。量測結果不代表該模型就是原作者。Colab 硬體依[當時供應狀況](https://research.google.com/colaboratory/faq.html)而定。

1. 在本目錄用 `python 02_qwen_features/evaluation/evaluate_v5.py` 建立 `local/g10_texts.csv`，只含官方訓練集的 ID 和文章。不要公開分享檔案。
2. 在私人 Colab 上傳 Notebook 並選 GPU。執行後依提示選取 CSV。預設只試跑 64 篇。可在測速格填入當前每小時用量 `UNITS_PER_HOUR` 估算剩餘推論用量，實際用量以 Colab 為準。
3. 確認預算後才將最後一格的 `RUN_FULL` 改成 `True` 並執行該格。下載 `g10_qwen_features.csv` 後中斷連線並刪除執行階段。
4. 在 Mac 以 [evaluate_v5.py](02_qwen_features/evaluation/evaluate_v5.py) 比較 V4 與外加六個特徵的候選。沿用本專案目前的 CP2 環境可在本目錄執行以下指令。若已裝好本目錄的 requirements，直接用該環境的 Python 即可。

```bash
. ./shared/env.sh
../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python -B 02_qwen_features/evaluation/evaluate_v5.py ~/Downloads/g10_qwen_features.csv
```

先看 grouped=False 的逐篇 BA，再比對完整題組、每題五篇及不均抽樣。結果另存至輸入特徵檔旁的 `.comparison.csv`、`.recall.csv` 及 `.paired.csv`。測試已用隨機初始化的小型 Qwen2 核對損失，並確認六欄全零時重現 V4。[V5 提交版](06_kaggle_submission/notebooks/g10_v5_qwen.ipynb) 已加入離線模型載入與逐篇推論。Kaggle 評分時不需要 Colab 的 CSV。T4 使用 FP16，與 Colab 上 BF16 的數值可能略有差異。

### V5 及 V7 的離線檢查

Kaggle 掛載的 Qwen 基礎模型權重 SHA-256 為 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796`，與 Hugging Face 的 8faed761 版本一致。Mac 以三種精度抽查 8 篇訓練文章和官方預覽。與原本 L4 的結果相比，一篇的負對數機率第 90 百分位差異超過初設的 0.10 門檻，FP32 相差約 0.40、FP16 約 0.45、BF16 約 0.26。對該篇使用交叉熵直接核對，每種精度下的平均和第 90 百分位均與特徵程式吻合。跨裝置無法保證逐筆一致。

分段檢查時，訓練資料使用先前的 Colab 特徵，另重用 S3 預覽機率和外部分類器快取。三種精度在 V5 和 V7 均通過 3 篇預覽的 Parquet 檢查，輸出標籤一致。這是格式與整合檢查，完整 Kaggle 重跑會重新擷取所有文章特徵。

## V4 的改動與驗證

[V4](06_kaggle_submission/notebooks/g10_v4_relative.ipynb) 沿用 V2 的三個輸入、CPU 與 Internet Off。V4 在 CP3 的五個驗證折均高於 V3。兩版的逐篇判斷差距僅 0.22 個百分點，改善主要來自同題比較。當測試文章難以分群或同一題出現多篇同模型文章時，改善幅度仍不確定。

| 本地情境 | V3 最終 | V4 逐篇 | V4 加同題特徵 | V4 最終 |
|---|---:|---:|---:|---:|
| 完整驗證折 | 54.12% | 48.71% | 51.53% | 59.97% |
| 每題留 10 篇 | 52.05% | 48.56% | 51.83% | 54.01% |
| 每題留 5 篇 | 49.42% | 48.53% | 51.11% | 51.55% |
| 各類抽樣比例不均 | 53.13% | 49.06% | 52.27% | 55.08% |
| 交換 25% 文章的群組 | 50.59% | 48.71% | 50.81% | 54.07% |
| 交換 50% 文章的群組 | 48.26% | 48.71% | 49.72% | 50.43% |
| 交換全部文章的群組 | 46.41% | 48.71% | 48.71% | 48.71% |

[評估程式](01_external_data/evaluation/evaluate_v4.py) 以每折 BA 等權平均。[逐折結果](01_external_data/results/v4_folds.csv) 中，cap 為 uneven 時，每個模型隨機分配一個介於 20% 和 100% 的保留比例。稀疏與不均抽樣各用五個種子。標籤只用於構造不均情境及計分。分群擾動每折用十個種子，循環交換選中文章的群號，交換比例不等於實際分錯率。這些測試仍無法模擬隱藏資料所有差異。快速模式沿用先前比對過零筆完全重複的外部快取。外部語料上游篩選及重複比較同一批驗證折，都可能讓本地結果過於樂觀。

[V4 程式](03_clustering_matching/features/relative_style.py) 保留 V2 的逐篇融合分數，再用以下三步調整。

1. 取外部 SVM 的 18 個分數、8 個長度與句子統計量、18 個用詞偏好分數。用詞偏好根據外部語料中每個詞在各模型的實際出現次數和按模型總詞數推算的期望次數，兩者各加 1 後取對數比，再對文章中已知的詞平均。詞彙表只用外部語料建立。
2. 以訓練折擬合兩個邏輯迴歸分類器。第一個輸入 44 維，第二個再加入該篇各特徵與同題平均的差，共 88 維。訓練時使用訓練折題號，推論時只從測試文字估群。僅考慮 2 至 18 篇的群，剔除與群內其他篇平均餘弦相似度低於 0.10 的文章。剩下至少兩篇才使用第二個分類器，其餘用第一個。將選中的分類器分數在每篇內標準化，再與 V2 逐篇分數等權融合。
3. 對融合分數乘 2.5 後做 softmax。在可信群內重複六次，若某模型的機率總和超過 1，將該欄除以這個總和的 0.8 次方，再按列正規化。允許重複預測。若要做逐篇對照，可將 Notebook 的 `USE_GROUPS` 改成 `False`。

[逐類召回率](01_external_data/results/v4_recall.csv) 顯示 13 類進步、5 類退步。Gemini 3.7 和 3.8 Flash 互判從 96 降至 86 篇。Claude Opus 5 召回率由 88.00% 降到 81.33%，GLM 5.3 和 Claude Fable 5 仍只有 22.00% 和 24.16%。[依題目重抽的區間](01_external_data/results/v4_comparison.csv) 僅描述固定折外預測的變異。比較過單詞、二連詞、三連詞及不同調整方式後，保留較簡單的單詞版。這是探索性實驗。

**本機驗證**已完成 V4 第 0 折的完整 Notebook 重跑，耗時 172.6 秒。訓練 2,160 篇、留出 539 篇，BA 為 0.5764。所有留出預測按 ID 比對均與快速模式一致。五折快速模擬與評估表相符。另用重複抽樣的 4,000 篇及均勻的模擬 S3 機率測試新增步驟，輸出形狀為 4,000 × 18，數值皆有限且各列總和為 1，這項測試只驗證程式能處理該規模。16 項自動測試通過。

## V3 的改動與驗證

[V3](06_kaggle_submission/notebooks/g10_v3_calibrated.ipynb) 沿用 [V2](06_kaggle_submission/notebooks/g10_external_soft.ipynb) 的輸入及分群規則。外部分類器對每篇文章給出 18 個分數。使用官方訓練折的分數及標籤訓練[多類別邏輯迴歸](01_external_data/models/calibrate.py)，先逐欄標準化，截在 ±5，採 C=0.1。將輸出的機率設下限 0.001，再取對數並在每篇內標準化，與 V2 的逐篇分數各占一半。最後才做同題軟性調整。校正器不使用 S3 的訓練內預測。Kaggle 推論時使用全體官方訓練資料擬合校正器。

| 本地五折 BA | V2 逐篇 | V3 逐篇 | V2 同題調整 | V3 同題調整 |
|---|---:|---:|---:|---:|
| 完整驗證折 | 45.04% | 48.49% | 51.45% | 54.12% |
| 每題保留 10 篇 | 44.94% | 48.55% | 49.59% | 52.05% |
| 每題保留 5 篇 | 45.01% | 48.09% | 47.35% | 49.42% |

[五折結果](01_external_data/results/v3_folds.csv) 皆有提升。[逐類召回率](01_external_data/results/v3_recall.csv) 中，調整後 Gemini 3.7 Flash 從 29.33% 升至 44.67%，Gemini 3.8 Flash 則從 62.67% 降至 54.00%。這批驗證折也用來比較不同特徵、分類器和融合方式，結果屬探索性估計。V3 已用快取 S3 預覽機率重跑外部模型訓練、校正、融合和輸出，官方三筆預覽的 Parquet 格式與 ID 檢查通過。尚未在 Kaggle 執行 V3。

## 本機模擬繳交

在專案根目錄執行以下任一指令。每次模擬只寫入本機，不會送到 Kaggle，也不會消耗提交額度。

```bash
# V9 Word 完整重跑第 0 折，以及用同一折的快取做對照
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v9word --fold 0
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --version v9word --fast --fold 0

# 快速比較 V5 與 V7，需先備妥 local/g10_qwen_features.csv 與 local/g10_texts.csv
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --version v5 --fold all
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --version v7 --fold all

# 快速查看 V4 的五折平均
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --fold all

# 正式提交前，從頭跑一次 V4 的第 0 折
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh

# 比較相同資料下的舊版本
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --version v3 --fold all
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --version v2 --fold all
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --version s3 --fold all

# 每題只留 5 篇，測試同題文章較少的情況
./part_c/02_advanced_research/06_kaggle_submission/scripts/simulate.sh --fast --cap 5 --seed 42
```

[啟動腳本](06_kaggle_submission/scripts/simulate.sh) 優先選用本目錄的 `.venv`，其次使用 CP2 環境和 `local/deps`，最後使用系統的 Python 3。若在其他電腦上重現，請先依下方「重現」安裝依賴與放置資料。也能在已安裝依賴的環境執行 `python 06_kaggle_submission/scripts/simulate_submission.py --help`。

- **完整模式**會在新 Python 行程依序執行所選 G10 Notebook 的 Python 程式格。使用原本的離線檢查與本機權重，除 S3 外，每折重新訓練外部分類器。若本機舊版工具在 `c-s3-assets/code/nltk_data/` 留下清單外的下載快取，模擬器用暫存副本隔離該目錄，保留 `code/stylo_kit/nltk_data/` 和 Notebook 的清單與雜湊檢查。原資料夾保持不變。預設只跑 V4 第 0 折，指定 `--fold all` 會重跑五次。僅適用於可信任的 G10 Notebook，沒有作業系統層級的隔離。
- **快速模式**使用原 CP3 的折外機率，除 S3 外都額外使用 `local/g10_external.npz`，V4、V5、V7、V8 和兩版 V9 也需要 `local/pool_v1.parquet` 計算用詞偏好。V3 校正器和 V4 的兩個分類器只在各折訓練部分擬合。快速模式不執行 Notebook，修改 Notebook、訓練流程或權重後應另跑完整模式。
- [模擬器](06_kaggle_submission/scripts/simulate_submission.py) 依 CP3 的題號分折，整題留出。測試檔只含 `id`、`text`，範例檔用固定類別佔位。模型一次預測整批，評分程式再按 ID 對齊，檢查欄位順序、筆數、ID 是否唯一且相符、缺值和標籤。每折產生獨立的 `local/simulations/` 子目錄，內含 `submission.parquet`、`report.json`，完整模式另存 `notebook.log`。這些預測對應本地留出資料，不可上傳當正式答案。
- **all** 是整折的 Balanced Accuracy。**public / private** 依固定種子將留出的題目隨機切成約 40% 和 60%，示範子集分數波動。若抽樣後某個子集未涵蓋 18 類，該分數會留空。模擬切法由本專案設定，沒有 Kaggle 隱藏資料，無法預測實際分數或名次。比較版本時請固定相同的折次、抽樣上限及種子。

## Kaggle 設定

V2 至 V4 使用 CPU。V5、V7、V8 和兩版 V9 建議使用 GPU T4 x2，程式只使用第一張 GPU，S3 沿用 CPU。關閉 Internet 並附加下列輸入。

1. [Name That LLM 競賽](https://www.kaggle.com/competitions/name-that-llm/data)。
2. 之前 S3 使用的 [c-s3-assets](../01_stylometry_and_fusion/CP3/C_kaggle_submission/kaggle_dataset/c-s3-assets/README.md)，含原始 MANIFEST、程式、NLTK 和完整的 RoBERTa 權重。
3. [prvsiyan 的 NTL public in-style pool v1](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1)，保留原始 `pool_v1.parquet`。Notebook 核對 SHA-256 後當場訓練，無須另外上傳新的權重。
4. V5、V7、V8 和兩版 V9 額外加入 [QwenLM Qwen2.5 Transformers 1.5b V1](https://www.kaggle.com/models/qwen-lm/qwen2.5/Transformers/1.5b/1)，選無 Instruct 後綴的基礎版。本機完整重跑時將此模型資料夾置於 `local/v5model/` 或設定 `G10_QWEN`。

若想量出同題調整在隱藏資料上的效果，對照版只改第一格程式中的 `USE_GROUPS = False`。兩者都輸出 `submission.parquet`。正式報告分開列出原 CP3 與外部語料實驗，註明哪些結果經過公開榜比較。若課程僅准官方資料，可引用下方官方資料對照結果，不能把此 Notebook 稱作僅使用官方資料。

## V2 各項改動的效果

固定 [CP3 五折](../01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/fold_source/shared_prompt_folds.csv)，以 prompt_id 隔離訓練及驗證。從本機 CP3 折外機率重播 S3，檢查 2,699 筆 ID、題號、標籤、折次、機率欄位順序及 argmax 與原始預測相符。每折單獨從驗證文字估群。下表為五折各自算 Balanced Accuracy 再等權平均。

| 分類器 | 逐篇 | 同題軟性調整 | 同題強制不重複 |
|---|---:|---:|---:|
| 原始 S3 | 38.52% | 44.67% | 49.12% |
| 四種文字特徵，僅官方訓練折 | 35.56% | 40.41% | 39.67% |
| S3 ＋ 上列官方分類器 | 40.23% | 44.56% | 47.16% |
| 四種文字特徵，僅外部文章 | 42.23% | 46.52% | 51.53% |
| S3 ＋ 外部分類器 | 45.04% | **51.45%** | 58.08% |

- **控制分類器後比較資料來源**。同一套文字特徵、分類器和融合規則，改用外部文章訓練第二個分類器，逐篇融合從 40.23% 升到 45.04%。這同時改變資料量、內容及來源分布，不能將差距全歸因於資料量。S3 的訓練方式未變。
- **比較同題處理**。外部融合後再加軟性調整，五折全部進步。相較原始 S3，合併 OOF 的 BA 差為 +12.93 個百分點，依題目做 2,000 次配對 bootstrap 的 95% 百分位區間為 +11.23 至 +14.59 個百分點。這只描述現有預測的抽樣變異，沒有涵蓋重訓、方案選擇、外部資料篩選或隱藏測試分布改變。
- [各折及稀疏測試](01_external_data/results/folds.csv) · [官方資料對照](01_external_data/results/control.csv) · [OOF 差異及區間](01_external_data/results/comparison.csv)。CSV 分數單位為 0–1。

## 為什麼不選 58.08%

訓練集有 149 題各 18 篇、1 題 17 篇，幾乎每題每個模型恰好出現一次。隱藏測試沒有提供題號，也沒有保證此結構。[其他參賽者曾回報](https://www.kaggle.com/competitions/name-that-llm/discussion/751802)強制配對在本地明顯進步，但公開榜略降。

| 同一批資料上的變動 | 逐篇融合 | 軟性調整 | 強制不重複 |
|---|---:|---:|---:|
| 原始各折 | 45.04% | 51.45% | 58.08% |
| 每題隨機保留 10 篇 | 44.94% | 49.59% | 49.88% |
| 每題隨機保留 5 篇 | 45.01% | 47.35% | 47.43% |
| 隨機挑 25% 文章交換群組 | 45.04% | 48.00% | 45.10% |
| 隨機挑 50% 文章交換群組 | 45.04% | 45.94% | 39.45% |
| 隨機交換整批群組 | 45.04% | 44.22% | 36.04% |

稀疏測試用真實題號抽樣，每折 5 個種子，抽完後僅用文字重新分群。擾動測試保留各群大小，隨機循環交換選中的群標，每折 10 個種子。交換比例不等於實際錯分率。這些是敏感度測試，無法推估隱藏集的狀況。逐篇融合不依賴分群，也是最重要的對照。[擾動測試結果](01_external_data/results/stress.csv)

## 如何接上 S3

1. [external.py](01_external_data/models/external.py) 把原文轉成單詞、字元、字形及功能詞四種表示。後兩者分別隱藏英文詞形與實詞，以保留標點和句型。各自做特徵雜湊、TF-IDF 和 L2 正規化，再串接成 491,520 維稀疏向量。以平均化 SGD 訓練線性 SVM，使用類別平衡權重。
2. [joint.py](03_clustering_matching/models/joint.py) 將原 S3 的對數機率和外部分類器的分數分別在每篇 18 類內標準化，再等權平均。這些是決策分數，沒有校準成機率。
3. 同一驗證折或整批測試資料內，以英文去停用詞 TF-IDF、餘弦距離和平均連結階層分群，距離門檻 0.90。TF-IDF 在這裡只供無標籤分群，分類器本身不在測試資料上訓練。原始各折推估分群的平均 ARI 約 0.960。測試文章會互相影響，不能宣稱最終預測逐篇獨立。
4. 只處理 2 至 18 篇的群。每篇分數先扣掉 0.6 倍群平均，對各篇新分數做 softmax，再從該篇新分數扣掉 0.6 倍同群其他篇對各類的機率總和。兩個 0.6 為本輪固定啟發式設定。允許多篇選到同一模型。強制不重複的 Hungarian 只在對照實驗使用。

## 公開 Notebook 讀碼紀錄

以下核對的是公開原始碼及其作者紀錄，沒有重跑大型推論。多個 Notebook 沿用同一套模型和程式，不能算作相互獨立的驗證。版本為 Kaggle 公開 API 讀取時的版本，連結可能指向後續修訂。

| Notebook | 觀察與 G10 的取捨 |
|---|---|
| [Alex Chilton，0.702，V31](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) | 結合外部模型、語言模型對 token 的評分與字形規則。G10 取用文字表示的思路，未加入人工禁用標籤。 |
| [Alex Chilton，0.734，V14](https://www.kaggle.com/code/alexchilton/name-that-llm-0-734-what-moved-the-board) | 彙整多次提交，GPT 家族另用類別標記語言模型與詞級文體模型。可作後續家族分類研究。 |
| [Kirill Tymchishin，V31](https://www.kaggle.com/code/kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets) | 結合 Qwen、Llama、DeBERTa、稀疏特徵、GLM 及同題推論。部分群透過動態規劃累加多種配對的機率，與只選一組最佳配對的 Hungarian 有別。G10 採用成本較低的軟性扣分。 |
| [banany338，V9](https://www.kaggle.com/code/banany338/name-that-llm-0-738-explained-readers-glm-kimi) | 沿用同一技術路線，再整合 Kimi、GPT 與前兩名對決模型。作者的 0.738 對應版本表 V4，不能當作每版都能得到的分數。 |
| [kozykappa，V55](https://www.kaggle.com/code/kozykappa/name-that-llm-5-post-processing-experiments) | 以同題文章校正近似模型的分數。需要可信的各模型證據，G10 暫不做依家族調權。 |

本輪僅使用原有 G10 資產與上述公開語料，未執行第三方 Notebook 或載入其二進位權重。

## 資料來源與限制

[prvsiyan / NTL public in-style pool v1](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1) 彙整 15 個來源、38,642 篇，採 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。各列的 source 與原套件 README 記錄原始作者。上游使用全體官方訓練資料的模型標點分布做過篩選，外部語料實驗無法滿足「驗證折從未影響上游資料選擇」的嚴格條件。與僅用官方訓練折的對照分開呈現。

本機去除非單詞字元及統一大小寫後，與官方文章完全相同的外部文章 0 篇。另以去停用詞的 TF-IDF 餘弦相似度檢查，對任一官方文章高於 0.6 的有 5 篇，對任一題目中心高於 0.6 的有 12 篇。這項檢查不參與分類，也無法排除同題改寫。[語料核對數據](01_external_data/results/pool_audit.json)

## 重現

由專案根目錄執行。需要 [CP3 重現步驟](../01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/README.md) 產生的本機 cache、官方 train.csv、外部資料集解壓後的 pool_v1.parquet。Kaggle Notebook 自行重訓，無須這些 OOF 快取。

```bash
cd part_c/02_advanced_research
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
. ./shared/env.sh
mkdir -p local
# 將原始 pool_v1.parquet 放入 local/
python 01_external_data/evaluation/audit_pool.py local/pool_v1.parquet
python 01_external_data/models/external.py local/pool_v1.parquet
python shared/evaluate.py
python 01_external_data/evaluation/evaluate_v3.py
python 01_external_data/evaluation/evaluate_v4.py
python 01_external_data/evaluation/control.py
python 01_external_data/evaluation/stress.py
python -m pytest -q
python 06_kaggle_submission/builders/build_notebook.py
```

[build_notebook.py](06_kaggle_submission/builders/build_notebook.py) 由原始 S3 Notebook 建立 V2、V3、V4、V5 和 V7。修改 external.py、joint.py、calibrate.py 或 relative_style.py 後需重建。原始資料、快取與權重不納入版控。

## V2 本機驗證與已知弱點

- 離線依序執行 Notebook 程式格，官方三筆預覽完成 `submission.parquet` 寫入及讀回。欄位、ID、列數、標籤、缺值與範例格式檢查均通過。耗時約 213 秒，主行程峰值記憶體約 3.32 GiB。將分類器建構抽成共用函式後，另用原版 S3 預覽機率重跑新增程式格，預測檔內容一致。
- 以重複取用的訓練文字與模擬 S3 機率檢查新增推論步驟的 4,000 列輸入，輸出維度與數值正常。這只測規模，不衡量準確度。V2 已完成 Kaggle 評分。
- [逐類 OOF 召回率](01_external_data/results/recall.csv) 中，預設版相較原 S3 有 15 類進步。退步的三類是 Gemini 3.7 Flash（42.67% → 29.33%）、GLM 5.3（20.67% → 10.67%）及 Kimi K3（31.33% → 29.33%）。後續應在內層驗證檢查家族混淆，避免直接依這批驗證標籤調權。

## V6 單折試驗，Colab 微調與 Mac 比較

使用 [Qwen2.5-7B 基礎模型](https://huggingface.co/Qwen/Qwen2.5-7B) 和 [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)。已在 Colab A100 上完成第 0 折兩輪微調。這份 Notebook 用於交叉驗證。

1. 在此資料夾載入 `. ./shared/env.sh` 後執行 `python 04_lora_finetuning/builders/build_v6.py` 即可重建 [Colab 筆記本](04_lora_finetuning/notebooks/g10_v6_colab.ipynb) 與 `local/g10_v6_train.csv`。CSV 含官方文章、標籤、ID 及 CP3 題目分折，僅供私人訓練。請勿公開或提交 CSV。
2. 在私人 Colab 上傳 Notebook，建議選 A100，保持 `RUN_FULL = False`，執行全部，依提示上傳 CSV。首次會下載約 15 GB 模型，然後試跑 3 步並恢復初始權重。用畫面上的即時每小時用量乘以預估分鐘數再除以 60，可粗估單折訓練所需單位。下載、驗證及閒置時間另計。
3. 若要繼續，在同一執行階段將最後一格改為 `RUN_FULL = True`，只執行該格。確認 `g10_v6_fold0.zip` 已下載後中斷並刪除執行階段。若只做試跑，記下耗時及顯存後即可中斷。換折需在新執行階段調整 `FOLD` 並重跑。
4. 回到本機執行 `python 04_lora_finetuning/evaluation/evaluate_v6.py ~/Downloads/g10_v6_fold0.zip`。需要既有 S3、V4 快取和外部語料，若有 V5 特徵會一併比較。結果存於 ZIP 旁的 `.comparison.csv`，包含單折 V6、基準及固定 80% 基準加 20% V6 的 Balanced Accuracy。外部語料的篩選與同題比較仍有前述限制。單折僅供初篩，不能直接推算公開榜成績。

使用 2,160 篇訓練與 539 篇驗證，題目互斥，分類器輸入僅有文字。分詞後最長 381 tokens，低於 512 上限。固定訓練兩輪，驗證資料不參與權重更新或選擇輪次。ZIP 僅含 LoRA、分類層、設定和驗證機率。下載的 ZIP 不可直接提交 Kaggle。

### 第 0 折結果（2026-12-15）

驗證集共 30 題、539 篇。已核對訓練檔雜湊、類別順序、驗證 ID、機率及權重。ZIP SHA-256 為 `4e0a0249ab9fc0d9b74318efcffc755e4c1f911cbd4beac1bdcad3af50cefa41`。

| 方法 | Balanced Accuracy | 答對篇數 |
|---|---:|---:|
| V6 逐篇分類 | 32.26% | 174 |
| V6 同題調整（探索） | 40.22% | 217 |
| V4 | 57.64% | 311 |
| V4 + V6 | 59.51% | 321 |
| V4 + 同題調整後的 V6（探索） | 59.87% | 323 |
| V5 | 60.43% | 326 |
| V5 + V6 | 60.05% | 324 |
| V5 + 同題調整後的 V6（探索） | 60.80% | 328 |

[預設融合](04_lora_finetuning/results/v6_fold0_comparison.csv) 採 80% 基準及 20% V6。V6 單獨預測時，將 101 篇判為 gpt-5.6-sol，沒有任何一篇判為 gpt-5.6-terra，這兩類實際各 30 篇。[逐類召回率](04_lora_finetuning/results/v6_fold0_recall.csv) 顯示直接融合使 V5 的 terra 召回率從 63.33% 降至 40.00%。

看到預設結果後，另用 V2 的 `soft_group` 處理逐篇標準化的 V6 對數機率，從文字推斷題組，經 softmax 後仍按 20% 混合。與 V5 相比改對 6 篇、改錯 4 篇。按題目做 2,000 次[配對重抽樣](04_lora_finetuning/results/v6_fold0_paired.csv)，BA 差值為 +0.37 個百分點，95% 區間約 −0.56 至 +1.30 個百分點。區間只反映本折固定預測的題目抽樣變異，未計方法選擇或重新訓練的變異。保留 V5 為優先候選，當時暫緩其餘四折。後續已搭配 V9 Word 完成五折。這些分數只適用於本地第 0 折。

## V7 分群與校正實驗

[五折評估程式](03_clustering_matching/evaluation/evaluate_v7.py) 以題目切分，驗證時只用文章推斷題組。共 55 組情境，每組 V5 分數均重現 [V5 紀錄](02_qwen_features/results/v5_folds.csv)。外部語料的上游篩選和反覆使用這五折的限制仍適用。

| 五折平均 BA | V5 | 只換分群 | 只加校正 | 新分群及校正 | V7 雙分群候選 |
|---|---:|---:|---:|---:|---:|
| 完整驗證折 | 60.97% | 61.31% | 60.86% | 61.34% | 61.34% |
| 每題 5 篇 | 52.38% | 52.78% | 52.01% | 52.59% | 52.71% |
| 各類保留比例不均 | 56.33% | 56.16% | 55.80% | 55.77% | 56.24% |

- [新分群](03_clustering_matching/models/v7.py) 的文字向量忽略只出現一次的詞，也過濾大量文章共有的詞。依平均連結分群後，只採用相似度足夠且不超過 18 篇的群組。
- 校正器用外層訓練題目再切四折，從未參與該次擬合的文章取得文體分類分數，分開學習逐篇和相對文體的多類別校正。未用可能見過外層驗證文章的 S3 分數學習校正。
- [逐折試驗表](03_clustering_matching/results/v7_folds.csv) 中 `groups` 為只換分群，`calibration` 為只加校正，`V7` 為同時替換兩項。查看初步結果後，另測 `consensus`，即 [V7 候選 Notebook](06_kaggle_submission/notebooks/g10_v7_consensus.ipynb) 的做法。V5 原分群及新分群各產生一份機率，再等權平均，未加入校正。
- 完整題組的雙分群版比 V5 多答對 10 篇，四折升、一折平。[逐類召回率](03_clustering_matching/results/v7_recall.csv) 有 11 類上升、3 類下降、4 類持平。[配對重抽樣](03_clustering_matching/results/v7_comparison.csv) 顯示合併折外預測的差值約 +0.37 個百分點，95% 區間 +0.04 至 +0.74 個百分點。此區間未反映重複比較與方法選擇。類別不均時略降，不能據此推算公開榜進步。

## 同隊 Colab 分工與回收

請先在 [Kaggle Team](https://www.kaggle.com/competitions/name-that-llm/team) 確認成員屬於同一隊，遵守[競賽私下分享規則](https://www.kaggle.com/competitions/name-that-llm/rules)。[同學說明](shared/team_colab/README.md) 與筆記本使用各自下載的官方原始 train.csv。分工包不含訓練文章、權重或帳號金鑰。只派發指定任務即可。

- A 和 B 分別以 SmolLM2-1.7B 及 Qwen2.5-0.5B 提取六欄文字特徵。模型之間的分詞不同，特徵各自建欄，避免直接用原始負對數機率比較不同模型的優劣。
- C 五折均已完成。各折獨立訓練，無須傳已有的第 0 折模型。回傳檔只能用於本機驗證。
- 在此目錄執行下列命令。回收時只列出已有的 CSV 或 ZIP，程式按檔內任務與折號核對，拒絕重複或錯誤版本，不會執行同學的程式。A、B 與兩者一起加入 V5 的結果會分開比較。C 只比較有回傳的折，表格會標示折數。結果寫入 `local/team_results/`。

```bash
# 重新建立工作包，先準備官方資料及 CP3 folds
python 02_qwen_features/evaluation/evaluate_v5.py
python 04_lora_finetuning/builders/build_v6.py
python shared/build_team.py
# 依照已取得的結果執行，任一檔案都可以單獨評估
python 02_qwen_features/evaluation/evaluate_team.py ~/Downloads/g10_A.csv ~/Downloads/g10_B.csv
python 02_qwen_features/evaluation/evaluate_team.py local/g10_v6_fold0.zip ~/Downloads/g10_v6_fold1.zip
```
