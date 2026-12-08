# B：基礎 EDA 與長度特徵

B 部分：資料分析與長度特徵交付

資料來源：
Kaggle Name That LLM 的 train.csv
https://www.kaggle.com/competitions/name-that-llm/data

執行方式：
將 eda.py 與 train.csv 放在同一資料夾。
安裝 pandas、matplotlib、seaborn 後，執行 python eda.py。
輸出檔案位於 outputs 資料夾。

特徵定義：
word_count：len(text.split())，以空白切分估計單字數。
char_count：len(text)，包含空白、標點與換行。
兩者都不等於模型 tokenizer 的 token 數。

資料處理：
保留原始文字，未移除標點或統一格式。
未因文章長度極端而刪除資料。
p002 缺少 claude-fable-5 的回答，不人工補造文章。

欄位用途：
id：文章對應鍵，合併其他特徵時使用。
prompt_id：供依題目分組驗證使用。
model：分類標籤。
word_count、char_count：候選數值特徵。

交接注意：
請以 id 合併其他特徵，不要只假設資料列順序相同。
id、prompt_id 與 model 不應當作文字分類模型的輸入特徵。
若需要標準化，應只在每折訓練資料上擬合，再套用至驗證資料。
本交付僅含訓練集特徵；測試文字需使用相同定義計算。
目前未驗證加入長度特徵是否改善分類效果。

## 從儲存庫執行

將競賽的 train.csv 放在 part_b_eda/，與 eda.py 同層。從儲存庫根目錄執行：

    python -m pip install -r part_b_eda/requirements.txt
    python part_b_eda/eda.py

結果位於 part_b_eda/outputs/。已提交的 CSV 與驗證紀錄為本次 Checkpoint 2 的輸出快照，重新執行會更新這些結果並產生圖表。原始資料需自行從競賽下載。

## 交付檔案

- eda.py：EDA、繪圖、特徵計算與驗證。
- outputs/checkpoint2_length_features.csv：2,699 筆訓練資料的長度特徵。
- outputs/checkpoint2_validation.txt：原始執行產生的 8 項 PASS 紀錄。
- outputs/length_summary.csv：整體長度統計。
- outputs/model_length_summary.csv：各模型單字數統計。

## 上傳前核對

已檢查 Python 語法、特徵筆數、ID 唯一性、缺失值、正整數長度及兩份統計摘要的一致性。本次上傳檢查未提供原始 train.csv，因此未重新執行完整 EDA 或獨立重算原始文字長度。
