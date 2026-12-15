"""Rebuild the self-contained notebook and its private input from the CP3 split."""
from hashlib import sha256
from pathlib import Path
import nbformat as nb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'local/g10_v6_train.csv'
CP3 = ROOT.parent / '01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds'


def prepare():
    data = pd.read_csv(ROOT.parent / 'name-that-llm/train.csv', dtype=str, keep_default_na=False)
    folds = pd.read_csv(CP3 / 'fold_source/shared_prompt_folds.csv', dtype=str)
    labels = pd.read_csv(CP3 / 'results/stacking/confusion_matrix_S3_soft_vote.csv', index_col=0).columns.tolist()
    data = data.merge(folds[['prompt_id', 'fold']], on='prompt_id', how='left', validate='many_to_one')
    assert data.id.is_unique and len(data) == 2699 and not data.isna().any().any()
    assert set(labels) == set(data.model) and len(labels) == 18
    INPUT.parent.mkdir(exist_ok=True)
    data[['id','prompt_id','text','model','fold']].to_csv(INPUT, index=False, lineterminator='\n')
    return sha256(INPUT.read_bytes()).hexdigest(), labels


def build(digest, labels):
    cells = []

    def add(text, code=False):
        cell = (nb.v4.new_code_cell if code else nb.v4.new_markdown_cell)(text.strip())
        cell.id = f'v6-{len(cells):02}'
        cells.append(cell)

    add("""# G10 V6 ｜ Qwen2.5-7B 文體分類試跑
使用私人 Colab 筆記本，建議選 A100。**首次執行全部只試跑 3 步**。確定有時間再連線，閒置也可能消耗額度。
選擇本機的 `g10_v6_train.csv`，內含官方訓練文章、標籤與題目切分。請勿公開筆記本輸出或資料。
預設第 0 折，只有文章文字進入 [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)。
用 [LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) 更新注意力層及另外訓練分類層。評估用的 ZIP 無法直接交 Kaggle。""")
    add("""import subprocess, sys, shutil, torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError('請先選擇支援 BF16 的 GPU，例如 A100')
free = torch.cuda.mem_get_info()[0] / 2**30
disk = shutil.disk_usage('/content').free / 2**30
print(f'{torch.cuda.get_device_name()}，可用顯存 {free:.1f} GiB，磁碟剩餘 {disk:.1f} GiB')
if free < 20 or disk < 17:
    raise RuntimeError('本次預留至少 20 GiB 顯存、17 GiB 磁碟空間，請先檢查執行階段')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                       'transformers==5.27.0', 'peft==0.22.0', 'accelerate==1.16.0'])""", True)
    add('## 1. 載入訓練函式')
    add((ROOT/'04_lora_finetuning/models/v6_lora.py').read_text(), True)
    add('## 2. 上傳 g10_v6_train.csv，核對版本與題目切分')
    add(f"""from google.colab import files
from transformers import AutoTokenizer, AutoModelForSequenceClassification
FOLD = 0
DIGEST = {digest!r}
LABELS = {labels!r}
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError('請只選 g10_v6_train.csv')
train, valid = split_input(next(iter(uploaded.values())), DIGEST, LABELS, FOLD)
del uploaded
print(f'第 {{FOLD}} 折，訓練 {{len(train)}} 篇，驗證 {{len(valid)}} 篇，題目無交集')""", True)
    add("""## 3. 下載基礎模型，試跑後還原
第一次會下載約 15 GB。分類層隨機初始化的警告是預期行為。時間粗估包含首次運算及長文章的成本，未計完整驗證和下載。""")
    add("""if 'model' in globals():
    raise RuntimeError('已載入模型。試跑完成後直接往下執行，換折請使用新的執行階段。')
set_seed(SEED)
tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, trust_remote_code=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'
tr = tokenize(train, tokenizer, LABELS)
va = tokenize(valid, tokenizer, LABELS)
base = AutoModelForSequenceClassification.from_pretrained(
    BASE, revision=REV, trust_remote_code=False, use_safetensors=True,
    attn_implementation='sdpa', dtype=torch.bfloat16, device_map={'': 0},
    pad_token_id=tokenizer.pad_token_id, num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)), label2id={s:i for i,s in enumerate(LABELS)})
model = adapt(base)
model.print_trainable_parameters()
trained = False
pilot_ready = None
pilot(model, tr)
pilot_ready = (FOLD, DIGEST, id(tr), id(va), id(valid), id(model))
print('試跑成功，已還原權重。請記下時間與峰值顯存。')""", True)
    add("""## 4. 選擇是否訓練這一折
第一次保持 `False`。確認成本後，把下方改成 `RUN_FULL = True`，**只執行這一格**。固定跑兩輪，完成會自動下載 ZIP。
若下載未啟動，從左側檔案面板下載 `/content/g10_v6_fold0.zip`。請確認下載完成後再中斷並刪除執行階段。""")
    add("""RUN_FULL = False
if not RUN_FULL:
    print('已停止在試跑階段。若暫時不訓練，請中斷並刪除執行階段。')
else:
    if trained or pilot_ready != (FOLD, DIGEST, id(tr), id(va), id(valid), id(model)):
        raise RuntimeError('本次已開始訓練或輸入有變更，請從新執行階段開始')
    trained = True
    fit(model, tr)
    probs = predict(model, va)
    archive = export_run('/content', model, valid, probs, LABELS, FOLD, DIGEST)
    hits = valid.model == np.array(LABELS)[probs.argmax(1)]
    print(f'第 {FOLD} 折 Balanced Accuracy = {hits.groupby(valid.model).mean().mean():.5f}', archive)
    files.download(str(archive))""", True)
    book = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name':'python3','display_name':'Python 3'}})
    for c in cells:
        if c.cell_type == 'code':
            compile(c.source, c.id, 'exec')
    nb.validate(book)
    nb.write(book, ROOT/'04_lora_finetuning/notebooks/g10_v6_colab.ipynb')


if __name__ == '__main__':
    digest, labels = prepare()
    build(digest, labels)
    print(INPUT, digest)
