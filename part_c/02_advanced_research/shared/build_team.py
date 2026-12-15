"""Create standalone Colab tasks, without redistributing any training passages or weights."""
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED

import nbformat as nb
import pandas as pd

from build_v6 import CP3, ROOT
from evaluate_v5 import INPUT as TEXTS

JOBS = {
    'Qwen7B': ('Qwen/Qwen2.5-7B', 'd149729398750b98c0af14eb82c78cfe92750796'),
    'A': ('HuggingFaceTB/SmolLM2-1.7B', 'effd688a12921b4cc83e3312b6feb579f70f9c71'),
    'B': ('Qwen/Qwen2.5-0.5B', '060db6499f32faf8b98477b0a26969ef7d8b9987')
}
TEAM = ROOT/'shared/team_colab'
SOURCE = ROOT.parent/'name-that-llm/train.csv'
INSTRUCTIONS = """# G10 同學分工

這份材料只給同一支 Kaggle 隊伍內有競賽資料使用權的成員。請先確認隊伍與競賽規則。請勿公開筆記本、資料或結果，也不需要共用帳號或 API 金鑰。

## 如何分配

| 順序 | 交給誰 | 只開這一份 | 要交回的檔案 |
|---|---|---|---|
| 1 | 一位有 T4 或更高規格 GPU 的同學 | A_SmolLM2.ipynb | g10_A.csv |
| 2 | 另一位有 T4 或更高規格 GPU 的同學 | B_Qwen05.ipynb | g10_B.csv |
| 選做 | 有 A100 或足夠 BF16 顯存的同學 | C_fold1 至 C_fold4 之中指定的一份 | g10_v6_fold1.zip 至 g10_v6_fold4.zip 中對應的一份 |

A、B 量測兩個不同模型對文章的預測難度，只使用文章文字，無須訓練。A 優先，因為現有 V5 已有 Qwen 家族的特徵。只有一人就先做 A。C 是為了驗證 7B 融合在其他折是否有用，第 0 折已完成，沒有額外資源可直接略過。若決定做 C，先跑第 1 折，再評估後續成本。每個任務只派一人。

## 每個人照這樣操作

1. 用自己的 Kaggle 帳號在 [競賽資料頁](https://www.kaggle.com/competitions/name-that-llm/data) 取得原始 train.csv，先解壓縮，請勿用 Excel 另存檔案。
2. 到 [私人 Colab](https://colab.research.google.com/) 上傳指定的 ipynb，切換 GPU 執行階段。先看當下的用量和餘額。
3. 保留最後一格的 RUN_FULL = False，按全部執行，提示時只上傳 train.csv。檔案錯誤時請重新核對來源，不要移除檢查。
4. 試跑結束，確認剩餘時間、可用額度、每小時用量。若願意使用自己的資源，將最後一格改為 RUN_FULL = True，只執行最後一格。若不繼續，立即中斷並刪除執行階段。
5. 確認指定的 CSV 或 ZIP 已下載。若未自動下載，從左側檔案面板的 /content 下載。請保持原檔名、ZIP 勿解壓，僅把結果私下交回隊內負責人。最後中斷連線並刪除執行階段，避免閒置。
6. 不用到 Kaggle 提交。若遇到錯誤，回報任務代號、GPU 型號和最後一段錯誤即可，勿傳帳號或授權資訊。
"""


def upload_source(raw):
    return f"""from google.colab import files
from pathlib import Path
from hashlib import sha256
import io, time, json
import numpy as np
import pandas as pd
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError('只能選一份 train.csv')
raw = next(iter(uploaded.values()))
if sha256(raw).hexdigest() != {sha256(raw).hexdigest()!r}:
    raise ValueError('請重新選取官方 train.csv，請勿以試算表軟體另存')
data = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
del uploaded, raw
assert data.id.is_unique and len(data) == 2699
"""


def make_features(job, raw):
    model, rev = JOBS[job]
    b = nb.read(ROOT/'02_qwen_features/notebooks/g10_v5_colab.ipynb', 4)
    c = b.cells
    c[0].source = f"""# G10 任務 {job} ｜ {model}
私人 Colab 選 T4 或更高規格。準備競賽原始 train.csv，僅使用文字做推論。預設先跑 64 篇，確認成本後再自行選擇是否繼續。只有同隊成員可私下交換結果。"""
    c[2].source = '## 1. 選取官方 train.csv'
    c[3].source = upload_source(raw) + f"""
data = data[['id','text']]
digest = sha256(data.to_csv(index=False, lineterminator='\\n').encode()).hexdigest()
assert digest == {sha256(TEXTS.read_bytes()).hexdigest()!r}
data = data.sample(frac=1, random_state=42).reset_index(drop=True)
print('核對完成', len(data), '篇')"""
    c[4].source = f'## 2. 載入凍結的 [{model}](https://huggingface.co/{model})'
    c[5].source = c[5].source.replace("MODEL = 'Qwen/Qwen2.5-1.5B'", f"MODEL = {model!r}\nREV = {rev!r}").replace(
        'from_pretrained(MODEL,', 'from_pretrained(MODEL, revision=REV,')
    c[9].source = f'## 4. 正式執行\n確認成本後，僅將下方 RUN_FULL 改為 True 並執行這格。同一工作階段可續跑。交回 g10_{job}.csv。'
    c[10].source = c[10].source.replace("    result.to_csv", f"""    result['job'] = {job!r}
    result['model_id'] = MODEL
    result['revision'] = REV
    result['precision'] = str(DTYPE)
    result.to_csv""").replace('g10_qwen_features.csv', f'g10_{job}.csv')
    if job == 'Qwen7B':
        original = nb.read(ROOT/'02_qwen_features/notebooks/g10_v5_colab.ipynb',4)
        c[0].source = """# G10 組長 ｜ Qwen2.5-7B 文章特徵
這份實驗用凍結的 7B 基礎模型重算 2,699 篇文章的六項特徵，與 V5 的 1.5B 特徵比較。無須 LoRA 權重。建議用私人 Colab A100。選取 g10_texts.csv，第一次全部執行只測 64 篇。模型下載約 15 GB，下載、試跑和待機也可能消耗額度。"""
        c[1].source += """
import shutil
if free < 20 * 2**30 or shutil.disk_usage('/content').free < 17 * 2**30:
    raise RuntimeError('建議切換到可用顯存至少 20 GiB、磁碟剩餘至少 17 GiB 的執行階段，例如 A100')"""
        c[2].source = original.cells[2].source
        c[3].source = original.cells[3].source
        c[5].source = c[5].source.replace('torch_dtype=DTYPE,', "torch_dtype=DTYPE, device_map={'': 0},").replace(".eval().to('cuda')",".eval()")
        c[9].source = """## 4. 只執行這一格完成剩餘文章
看過試跑時間及用量後，將下方 RUN_FULL 改成 True，僅執行此格。下載 g10_Qwen7B.csv 後中斷並刪除執行階段。若瀏覽器擋下下載，從左側檔案面板下載 /content/g10_Qwen7B.csv。"""
    return b


def make_fold(fold, raw):
    b = nb.read(ROOT/'04_lora_finetuning/notebooks/g10_v6_colab.ipynb',4)
    folds = pd.read_csv(CP3/'fold_source/shared_prompt_folds.csv').set_index('prompt_id').fold.to_dict()
    c = b.cells
    c[0].source = f"""# G10 選做 C ｜ 7B LoRA 第 {fold} 折
使用有至少 20 GiB 可用顯存且支援 BF16 的 GPU，建議 A100。需要官方 train.csv。先試跑 3 步，再決定是否花費額度。只做分配給你的這一折，請勿公開資料或筆記本。"""
    c[4].source = '## 2. 選取官方 train.csv，核對並建立分折'
    original = c[5].source
    settings = original[original.index('from transformers'):original.index('uploaded =')].replace('FOLD = 0', f'FOLD = {fold}')
    c[5].source = upload_source(raw) + settings + f"""
fold_map = {folds!r}
data['fold'] = data.prompt_id.map(fold_map)
packed = data[['id','prompt_id','text','model','fold']].to_csv(index=False, lineterminator='\\n').encode()
train, valid = split_input(packed, DIGEST, LABELS, FOLD)
print('第', FOLD, '折，訓練',len(train),'篇，驗證',len(valid),'篇')"""
    c[8].source = c[8].source.replace('fold0.zip',f'fold{fold}.zip')
    return b


def main():
    raw = SOURCE.read_bytes()
    TEAM.mkdir(exist_ok=True)
    owner = make_features('Qwen7B',raw)
    nb.validate(owner)
    for cell in owner.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
            assert not cell.outputs
    nb.write(owner, ROOT/'02_qwen_features/notebooks/g10_owner_qwen7b.ipynb')
    (ROOT/'local').mkdir(exist_ok=True)
    books = {'A_SmolLM2':make_features('A',raw), 'B_Qwen05':make_features('B',raw)}
    books.update({f'C_fold{k}':make_fold(k,raw) for k in range(1,5)})
    (TEAM/'README.md').write_text(INSTRUCTIONS)
    with ZipFile(ROOT/'local/G10_team_colab.zip','w',compression=ZIP_DEFLATED) as z:
        z.write(TEAM/'README.md','README.md')
        for name,book in books.items():
            nb.validate(book)
            for cell in book.cells:
                if cell.cell_type=='code':
                    compile(cell.source, cell.id, 'exec')
                    assert not cell.outputs
            p = TEAM/(name+'.ipynb')
            nb.write(book,p)
            z.write(p,p.name)

    # Smaller archive for the active round. Keep the optional LoRA tasks separate.
    instructions = '\n'.join(line for line in INSTRUCTIONS.splitlines()
                              if not line.startswith(('| 選做','A、B 量測')))
    instructions = instructions.replace('CSV 或 ZIP','CSV').replace('、ZIP 勿解壓','')
    with ZipFile(ROOT/'local/G10_round1_AB.zip','w',compression=ZIP_DEFLATED) as z:
        z.writestr('README.md', instructions)
        for name in ('A_SmolLM2.ipynb','B_Qwen05.ipynb'):
            z.write(TEAM/name,name)

if __name__=='__main__':
    main()
