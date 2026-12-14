# c-s3-assets — Name That LLM S3（等權重 Soft Voting）離線推論所需檔案

這個資料集**不含任何競賽資料或由競賽資料訓練出的模型**；最終模型在 Submission Notebook 內以 `train.csv` 重新訓練。

| 路徑 | 內容 | 來源 |
|---|---|---|
| `code/s3_pipeline.py` | S1／S2／S3 的訓練與推論流程 | C 組新寫；邏輯重用下列已驗證程式 |
| `code/cp2_experiments.py`、`code/stylo_features.py` | TF-IDF＋文體（CP2 E4）的特徵矩陣與 LR 設定 | `C_checkpoint2_feature_engineering/`（逐字複製） |
| `code/stylo_kit/` | 122 個文體特徵、StyloFeaturizer、FusionHead、訓練程序；內附 NLTK `punkt_tab` 英文切句模型 | `C_integration_kit/`（stylo_kit 1.0.0，逐字複製） |
| `roberta-base/` | 預訓練 roberta-base（config、tokenizer、`model.safetensors`） | Hugging Face `roberta-base`，revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`，MIT License；未經任何微調 |
| `MANIFEST.sha256` | 上述所有檔案的 SHA-256；Notebook 執行時逐一比對 | — |

`model.safetensors` 的 SHA-256（`5bde1d28…ade81`）與 Hugging Face 上該 revision 的 LFS 物件識別碼相同。
