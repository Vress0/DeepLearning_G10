# 組長這一輪先做什麼

**這輪必做的訓練都已完成。** 組長的 SmolLM2-1.7B 與同學 B 的 Qwen2.5-0.5B 都已通過驗證。已在 Mac 完成 [A、B 與 A＋B 比較](NEXT_STEPS.md)，維持原版 V9 Word，無須重跑。選做 C 的五折已全部驗證，五份原始 ZIP 都已保存在 `local/`。

組長已完成 [ModernBERT-base 第 0 折](../../04_lora_finetuning/notebooks/g10_owner_modernbert.ipynb)。單模型 BA 為 28.89%，以 20% 權重加入 V9 Word 後從 61.54% 變成 61.34%。[核對結果](../results/owner_modernbert_fold0.csv) 顯示這一折未見提升，先不擴跑。私有備份在 `local/g10_owner_modernbert_fold0.npz`，只含驗證 ID、類別、機率和設定，未包含權重。

## 五折已收齊，可以停止訓練

固定使用 80% V9 Word 加 20% Qwen2.5-7B LoRA。2,699 篇折外驗證文章的 BA 從 63.01% 升到 63.75%，改對 78 篇、改錯 58 篇。四折改善，第 4 折下降。按題目重抽的 95% 差值區間為 −0.04 至 +1.52 個百分點，還不能確定融合有穩定優勢。詳見[五折評估](NEXT_STEPS.md)與[配對結果](../results/lora_v9_01234_paired.csv)。

五份原始 ZIP 均已核對。[兩版 V9 的公開分數](../../06_kaggle_submission/reports/V9_KAGGLE.md)已確認。V9 Word 為 0.464，加上 20% LoRA 後為 **0.477**，是七次提交中的最高分。以下操作留作日後重現。

## 第 1 折重現方式（已完成，無須重跑）

要延續原本的 BF16 實驗，請用 [C_fold1.ipynb](../../shared/team_colab/C_fold1.ipynb)，回收 `g10_v6_fold1.zip`。若只有 T4，可另做下面的量化實驗。兩者使用相同的 120 題訓練、30 題驗證，但模型精度和每次前向傳播的篇數不同。分開報告，不能合併當作同一個設定的多折結果。

1. 新開私人 Colab T4 執行階段，上傳 [C_fold1_T4.ipynb](../../shared/team_colab/C_fold1_T4.ipynb)。先保留 `RUN_FULL = False`，按「全部執行」，選擇從 [Kaggle 競賽資料頁](https://www.kaggle.com/competitions/name-that-llm/data)下載的 `train.csv`。不要修改舊版的 20 GiB 門檻。
2. 等 3 步試跑成功後，看峰值顯存、預估時間和剩餘額度。要繼續才把最後一格改為 `RUN_FULL = True`，只執行該格。中途斷線無法續跑。
3. 下載 `g10_v6_t4_fold1.zip` 後中斷並刪除執行階段。ZIP 放在 Mac 下載項目，雙擊 [check_t4.command](../../04_lora_finetuning/scripts/check_t4.command)。程式會核對設定、權重雜湊、驗證 ID 和機率，將 80% V9 Word 加 20% QLoRA 跟同折 64.44% 基準比較，另存 `local/team_results/v9word_t4_fold1.csv`。ZIP 僅供本機驗證。

## ModernBERT 重現方式（已完成，無須重跑）

1. 私人 [Colab](https://colab.research.google.com/) 上傳上面的 ipynb，選 GPU，先看帳戶用量。試跑也可能計費。選檔時用 [Kaggle 競賽資料頁](https://www.kaggle.com/competitions/name-that-llm/data)提供的 `train.csv`，不要選 g10_texts.csv。
2. 保留最後一格 `RUN_FULL = False`，按「全部執行」。會下載指定版本的權重，使用較長的 48 篇訓練文章試跑 3 步，顯示所需時間和峰值顯存。試跑模型會釋放。若暫停，請立即中斷連線並刪除執行階段。
3. 確認成本能接受才將最後一格改為 `RUN_FULL = True`，只重跑最後一格。程式重新載入原始模型，用 2,160 篇文章訓練兩輪，最後一次評估另外 30 題的 539 篇。若執行階段中斷，訓練無法接續。
4. 下載 `g10_owner_modernbert_fold0.npz` 到 Mac 下載項目。若沒有自動下載，從 Colab 左側檔案區的 /content 取回。確認拿到檔案後中斷連線並刪除執行階段。此檔只供本機核對，含驗證文章 ID 和機率，請勿公開或上傳到 Kaggle。
5. 雙擊 [check_owner.command](../../04_lora_finetuning/scripts/check_owner.command)。預設讀取下載項目下的原檔名，可從終端機指定另一個路徑。工具核對輸入雜湊、模型版本、折號、類別和 ID，按 ID 對齊後輸出單模型、V9 Word、80% V9 Word 加 20% ModernBERT 的三組 BA 及改對、改錯篇數。結果存至 `local/team_results/owner_modernbert_fold0.csv`。

若要重現原版第 2 折的結果，使用下方第二行。第一行是組長的結果檢查。兩者均從專案根目錄執行。

```sh
./part_c/02_advanced_research/04_lora_finetuning/scripts/check_owner.command
cd part_c/02_advanced_research && . ./shared/env.sh && ../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python -B 04_lora_finetuning/evaluation/evaluate_v9_lora.py local/g10_v6_fold2.zip --fold 2
```

第 0 折一律對照 V9 Word 快速模擬的 **61.54%**，第 1 至 4 折對照同版 **64.44%、59.63%、63.89%、65.56%**。同一折內看差值。先前第 0 折 CPU 完整重跑為 61.91%，有 3 筆預測與快取不同，這輪都使用快取做對照。第 0 折已多次用於探索。若沒有改善，先停在單折，不直接投入其餘折次。

## Mac 已完成的權重比較

[重跑程式](../evaluation/owner_weights.py) 固定原來按題目切分的五折。每折 1 組完整驗證，3 種抽樣和 4 種固定批次各 5 個種子，共 180 組。各組的原始 V9 Word 都核對過舊紀錄。表中為每折、每種子等權平均的平衡準確率，抽樣使用相同資料，不是 180 次獨立實驗。

| 條件 | 文體權重 35% | 原始 50% | 65% | 80% |
|---|---:|---:|---:|---:|
| 完整驗證折 | 61.72% | 63.01% | 63.20% | 63.19% |
| 每批約 30 篇，每題 2 篇 | 49.23% | 49.10% | 47.87% | 45.36% |
| 每題 5 篇，整折一批 | 52.02% | 53.01% | 53.39% | 53.87% |

權重指匹配前的文體與用詞分類器分數占比，剩餘分數由 S3 和外部語料分攤。65% 在完整題組較原版提高約 0.18 個百分點，但合併折外預測的配對 95% 區間從 −0.64 到 +0.96 個百分點，且固定每題兩篇時下降 1.24 個百分點，先沿用 50%。此參數與匹配後的 80:20 模型融合分開處理。

加入 20% 既有 Rq 或 M5 微調 RoBERTa 後，完整題組分別為 63.12% 和 63.09%，配對區間都包含零。Qwen 7B LoRA 的[九種情境](../results/lora_v9_01234_cases.csv)在五折平均下都改善，第 4 折則有八種下降。外部語料的上游篩選及同批驗證限制見[檢查說明](LEAKAGE_AUDIT.md)。

[逐折逐次表](../results/owner_weight_runs.csv) · [五折摘要](../results/owner_weights.csv) · [配對區間](../results/owner_weight_paired.csv) · [LoRA 第 0 折](../results/owner_lora_fold0.csv)


## Mac GPU 對比學習

[一鍵重跑](../scripts/run_contrast.command) 使用 MPS GPU 和已存的固定特徵，離線完成五折、三個種子、兩種損失函數的對照。此實驗已完成，正常情況無須重跑。重跑會更新本機對比學習輸出。程式在 [mac_contrast.py](../analysis/mac_contrast.py)，結果見[五折 BA](../results/mac_contrast_folds.csv)與[配對比較](../results/mac_contrast_paired.csv)。融合後未超過 V9 Word，維持原版。
