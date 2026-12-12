# B 組員的資料分析與跨組核對

## 執行方式

以下指令從 part_b_eda 目錄執行。原開發環境使用 Python 3.13.3，套件版本記錄在 requirements.txt。請將 [Kaggle Name That LLM](https://www.kaggle.com/competitions/name-that-llm/data) 的 train.csv 放在 eda.py 旁。

    python -m pip install -r requirements.txt
    python eda.py

程式會更新 outputs 下的五張圖、模型與題目分布、整體與各模型長度統計、checkpoint2_validation.txt 及長度特徵 CSV。若驗證失敗，請先檢查報告，避免誤用先前產生的特徵。

## Checkpoint 3 第一週

將下列組員提供的檔案放進 week1_final。這次提交未包含這些輸入資料。

- A 的 fold_assignments.csv 提供比對基準。
- C 的 raw_stylo_features.csv 與 feature_definitions_cp2.csv 提供文體特徵和欄位定義。
- D 的 oof_predictions.csv 使用全量微調折外預測，須含 id、prompt_id 及 true_model。

先將本次 EDA 產生的特徵複製到驗證資料夾，再執行核對。下列指令適用於 macOS 和 Linux。

    mkdir -p week1_final/outputs
    cp outputs/checkpoint2_length_features.csv week1_final/outputs/
    python week1_final/check_ids.py

最新報告寫入 week1_final/outputs/week1_id_check.txt。程式遇到第一項異常就停止，修正後請重新執行。

## 如何解讀結果

- 2,699 個文章 ID 全部對齊。B、D 和原文的題號與真實標籤均與 A 一致。C 沒有這兩欄，核對範圍為 ID、122 個特徵的欄位及數值完整性。程式沒有檢查分折配置或評估預測準確率。
- B 的 word_count 依空白切分，C 的 n_words 以正規表示式辨識單字。兩者都能從原文重現，1,147 篇（42.50%）的單字數不同。例如 it—no 在 B 計為一個單字，在 C 計為兩個。兩者均不同於模型的 token 計數方式。
- char_count 與 n_chars 包含空白與標點，逐篇一致。保留原文與極端長度樣本，未補造 p002 缺少的 claude-fable-5 回答。
- 合併資料請用 id 對齊。id、prompt_id 與 model 分別用於識別、分組與標籤，勿當作分類輸入。若需標準化，只用每折訓練資料擬合。測試集沿用訓練集的特徵定義。長度特徵的分類效益仍需實驗驗證。
