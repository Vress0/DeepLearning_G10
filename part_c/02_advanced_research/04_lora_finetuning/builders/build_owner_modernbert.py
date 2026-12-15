"""Build the owner's stand-alone one-fold experiment. No training text or weights embedded."""
from pathlib import Path
import nbformat as nb
from evaluate import load_s3

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT/'04_lora_finetuning/notebooks/g10_owner_modernbert.ipynb'


def build():
    data, labels, _ = load_s3()
    heldout = sorted(data.loc[data.fold.eq(0), 'prompt_id'].unique().tolist())
    cells = []
    def add(text, code=False):
        c = (nb.v4.new_code_cell if code else nb.v4.new_markdown_cell)(text.strip())
        c.id = f'owner-mb-{len(cells):02d}'
        cells.append(c)
    add("""# G10 組長實驗 ｜ ModernBERT-base 第 0 折
目標是看另一種編碼器能否補足 V9 Word。用官方訓練集微調 18 類分類器，驗證題目整組留出。這份筆記本和同學 C 的 Qwen 7B 第 1 折可以同時執行。

在私人 Colab 選 GPU，先查看用量。從 [競賽資料頁](https://www.kaggle.com/competitions/name-that-llm/data) 下載原始 train.csv。程式會從 [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) 下載指定版本。試跑也可能消耗額度。先保持最後一格 RUN_FULL = False，再按「全部執行」。""")
    add("""import subprocess, sys, gc, torch
if not torch.cuda.is_available():
    raise RuntimeError('請先在 Colab 選取 GPU 執行階段。')
print(torch.cuda.get_device_name(), '可用顯存 %.2f GiB' % (torch.cuda.mem_get_info()[0]/2**30))
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.27.0'])""", True)
    add('## 1. 訓練與檢查函式')
    add((ROOT/'04_lora_finetuning/models/owner_modernbert.py').read_text(), True)
    add('## 2. 上傳一份原始 train.csv，保留 30 道題目作第 0 折驗證')
    add(f"""from google.colab import files
HELDOUT = {heldout!r}
LABELS = {labels.tolist()!r}
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError('請只選一份 train.csv')
tr, va = split_csv(next(iter(uploaded.values())), HELDOUT, LABELS)
del uploaded
print('訓練', len(tr), '篇，驗證', len(va), '篇')""", True)
    add('## 3. 用較長的 48 篇訓練文章試跑 3 步，完成後釋放試跑模型')
    add("""ready = False
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
seq = tokenize_texts(tok, tr.text)
y = pd.Index(LABELS).get_indexer(tr.model)
probe = fresh_model(LABELS, 'cuda')
try:
    seconds, n = train_model(probe, seq, y, pilot=True)
    assert n == 3
    print('試跑成功，3 步 %.1f 秒。以長文試跑推估 270 步約 %.1f 分鐘，未含驗證與下載。' %
          (seconds, seconds * 270 / n / 60))
finally:
    del probe
    gc.collect()
    torch.cuda.empty_cache()
ready = True""", True)
    add("""## 4. 確認用量後，決定是否訓練兩輪
願意繼續才把下一格的 RUN_FULL 改成 True，僅執行這一格。從原始預訓練權重重新開始，完成後下載 g10_owner_modernbert_fold0.npz，交給 Mac 比對。請勿提交到 Kaggle。若不繼續或已確認下載，請中斷連線並刪除執行階段。""")
    add("""RUN_FULL = False
if not RUN_FULL:
    print('目前只有試跑。若暫停，請中斷連線並刪除執行階段。')
else:
    if not ready:
        raise RuntimeError('請先完成試跑。已跑過正式訓練請從左側檔案區下載結果。')
    ready = False
    model = fresh_model(LABELS, 'cuda', cached=True)
    elapsed, steps = train_model(model, seq, y, pilot=False)
    probs = predict(model, tokenize_texts(tok, va.text))
    export(OUTFILE, va, LABELS, probs, steps)
    correct = va.model == np.asarray(LABELS)[probs.argmax(1)]
    print('第 0 折單模型 BA %.4f，正式訓練 %.1f 秒' % (correct.groupby(va.model).mean().mean(), elapsed))
    print('請確認下載', OUTFILE, '後中斷連線並刪除執行階段。')
    files.download(OUTFILE)""", True)
    book = nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    nb.validate(book)
    for c in cells:
        if c.cell_type == 'code':
            compile(c.source, c.id, 'exec')
    return book


if __name__ == '__main__':
    nb.write(build(), BOOK)
    print(BOOK)
