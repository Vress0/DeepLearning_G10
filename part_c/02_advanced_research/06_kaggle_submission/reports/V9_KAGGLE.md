# G10 V9 提交與重現

這兩份私人 Notebook 使用同一個 Name That LLM 競賽輸入，關閉網路，在 Kaggle T4 GPU 上執行。各自讀取當次的 test.csv 並輸出 submission.parquet。提交與成績以 [Kaggle 紀錄](https://www.kaggle.com/competitions/name-that-llm/submissions) 為準。

| 候選 | Notebook | 額外輸入 |
|---|---|---|
| V9 Word | [本機](../notebooks/g10_v9_word.ipynb) / [Kaggle](https://www.kaggle.com/code/shenryan/g10-v9-word) | 無 |
| V9 Word LoRA | [本機](../notebooks/g10_v9_word_lora.ipynb) / [Kaggle](https://www.kaggle.com/code/shenryan/g10-v9-word-lora) | [Qwen2.5-7B 基礎版 v1](https://www.kaggle.com/models/qwen-lm/qwen2.5/Transformers/7b/1) 與 [私人五折權重](https://www.kaggle.com/datasets/shenryan/g10-v9-lora5) |

共用輸入為競賽、shenryan/c-s3-assets、[NTL public in-style pool v1](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1) 及 [Qwen2.5-1.5B 基礎版 v1](https://www.kaggle.com/models/qwen-lm/qwen2.5/Transformers/1.5b/1)。兩版均沿用 V8 的文體、凍結特徵與外部資料，V9 Word 只在訓練文章估計 IDF，依詞彙相似度分群。

## 兩筆提交均已完成評分

| 版本 | 提交編號 | 本機折外 BA | Kaggle 公開分數 |
|---|---|---:|---:|
| V9 Word | 59911476 | 63.01% | 0.464 |
| V9 Word 加 20% LoRA | 59911732 | 63.75% | **0.477** |

融合版比 V9 Word 在本機提高 0.74 個百分點，在公開榜提高 1.3 個百分點。兩組差值分別來自不同的文章與 LoRA 預測方式。

V9 Word 和五折 LoRA 融合版已分別於 12 月 15 日 17:04、17:12（台灣時間）正式提交。兩版的 63.01% 和 63.75% 來自本機折外驗證。隱藏測試時，融合版將五組 LoRA 機率平均後再與 V9 Word 加權。[官方 CLI 回執](../../05_generalization_analysis/results/v9_kaggle_receipts.csv)保留提交編號與查核時間。兩次一般執行分別耗時 1,539.8 秒和 1,917.7 秒，兩份 Parquet 都通過三筆範例 ID、欄位與類別檢查。這次沒有更動最終入選版本。

## 兩種分數如何解讀

- [五折折外驗證](../../05_generalization_analysis/results/lora_v9_01234_paired.csv)中，每篇文章只能由訓練時未見過該題的那一折 LoRA 預測。V9 Word 的 BA 為 63.01%，加上 20% 的 LoRA 後為 63.75%，差值的 95% 配對區間為 −0.04 至 +1.52 個百分點。
- 真正的隱藏測試文章不在官方訓練集中。融合版針對每篇測試文章計算五個分類器的 softmax 機率，先等權平均，再以 20% 權重加入 80% 的 V9 Word 機率。這種五模型平均沒有獨立的本機分數。若拿五個模型在原訓練集上平均，會混入看過驗證文章的模型。
- Kaggle 一般執行輸出的範例文章僅供驗證格式。正式提交由 Kaggle 用隱藏資料重新執行，公開分數無法由範例或本機分數直接推算。

## 融合版從何而來

從 `part_c/02_advanced_research` 載入 `. ./shared/env.sh` 後執行 `python -B 06_kaggle_submission/builders/build_v9_lora.py`。程式驗證原始 V9 Word 雜湊與 local 內五份原始 ZIP 的折號、資料、分類順序、權重與參數。它只將每折的 q、v 低秩矩陣和分類頭打包成 `local/v9_ship/weights/g10_v9_lora5.safetensors`，不含文章、文章 ID、逐篇機率或登入資料。維持資料集與程式為私人。Notebook 會核對對應的 SHA-256，重建檔案時必須保持兩者配對。

[v9_lora_inference.py](../../04_lora_finetuning/models/v9_lora_inference.py) 先核對模型與權重檔，依訓練設定保留最長 512 個 token，超長時取頭尾各 256 個。詞嵌入留在 CPU，共用一份 7B 主幹，依序安裝與移除每折的低秩更新，完成後釋放顯存，再執行 V9 Word。[測試](../../tests/test_v9_lora_inference.py) 使用小型 Qwen2 與 PEFT 對照五折機率，並檢查權重綁定、長文切詞、錯誤輸入與輸出格式。
