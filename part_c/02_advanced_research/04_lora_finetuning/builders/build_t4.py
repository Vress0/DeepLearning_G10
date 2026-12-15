"""Build the optional T4 experiment from team C's exact Fold 1 notebook."""
from inspect import getsource
from pathlib import Path

import nbformat as nb

TEAM = Path(__file__).resolve().parents[2] / 'shared/team_colab'
TARGET = TEAM / 'C_fold1_T4.ipynb'

SETUP = """import subprocess, sys, shutil, torch
if not torch.cuda.is_available():
    raise RuntimeError('請先在 Colab 選取 GPU 執行階段，例如 T4')
free = torch.cuda.mem_get_info()[0] / 2**30
disk = shutil.disk_usage('/content').free / 2**30
print(f'{torch.cuda.get_device_name()}，可用顯存 {free:.1f} GiB，磁碟剩餘 {disk:.1f} GiB')
if disk < 17:
    raise RuntimeError('下載模型需要預留 17 GiB 磁碟空間，請使用新的執行階段')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                       'transformers==5.27.0', 'peft==0.22.0', 'accelerate==1.16.0',
                       'bitsandbytes>=0.49,<1'])
import bitsandbytes as bnb
print('bitsandbytes', bnb.__version__, '｜ NF4 雙重量化、FP16 運算、每次 1 篇')"""


# The next two functions execute in the notebook with the shared V6 cell's imports.
def load_nf4(tokenizer, labels):
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=['score'])
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE, revision=REV, trust_remote_code=False, use_safetensors=True,
        attn_implementation='sdpa', dtype=torch.float16, device_map={'': 0},
        quantization_config=quant, pad_token_id=tokenizer.pad_token_id, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={s: i for i, s in enumerate(labels)})
    layers = sum(isinstance(m, bnb.nn.Linear4bit) for m in base.modules())
    if not getattr(base, 'is_loaded_in_4bit', False) or not layers or isinstance(base.score, bnb.nn.Linear4bit):
        raise RuntimeError('量化檢查失敗，請確認基礎模型為 4 位元且分類層未量化')
    print('4 位元線性層數量', layers)
    # adapt() enables non-reentrant checkpointing and keeps trainable parameters FP32.
    return adapt(prepare_model_for_kbit_training(base, use_gradient_checkpointing=False))


def train_step(model, samples, indices, optimizer, scaler, params):
    # Accumulate one article at a time. The last group can have fewer than 16 articles.
    for attempt in range(9):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for i in indices:
            logits, target = forward_batch(model, [samples[i]])
            loss = torch.nn.functional.cross_entropy(logits, target)
            scaler.scale(loss / len(indices)).backward()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError('FP16 損失異常，已停止訓練')
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if torch.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            return total
        if not scaler.is_enabled():
            break
        # Never count an overflow as an optimizer update.
        scaler.update(new_scale=scaler.get_scale() / 2)
        print('梯度溢位，降低縮放倍率後重試同一批', attempt + 1)
    raise FloatingPointError('梯度持續異常，已停止訓練')


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Check V6 template before rebuilding T4: {old[:60]}')
    return src.replace(old, new)


def build():
    book = nb.read(TEAM / 'C_fold1.ipynb', 4)
    cells = book.cells
    cells[0].source = """# G10 選做 C ｜ T4 版 Qwen2.5-7B QLoRA 第 1 折
在新的私人 Colab T4 執行階段使用官方 `train.csv`。先保留 `RUN_FULL = False`，全部執行只試跑 3 步。下載、試跑與閒置都可能計費。

這份使用 4 位元 NF4 權重、FP16 運算和梯度累積，保留原本每次更新最多 16 篇、512 token、2 輪與題目切分。請與原版 BF16 分開記錄。ZIP 只用於隊內比較，請勿公開或提交 Kaggle。"""
    cells[1].source = SETUP
    src = cells[3].source
    src = replace_once(src, 'BATCH = 2', 'BATCH = 1')
    src = replace_once(src, 'torch.bfloat16', 'torch.float16')
    src = replace_once(src, '請使用本次產生的 g10_v6_train.csv 原始檔', '請檢查原始 train.csv 與題目切分')
    src = replace_once(src, 'def fit(', getsource(train_step) + '\n\ndef fit(')
    src = replace_once(src, '    model.train()', """    model.train()
    scaler = torch.amp.GradScaler('cuda', enabled=next(model.parameters()).is_cuda, init_scale=128.)""")
    start = src.index('            optimizer.zero_grad', src.index('def fit('))
    end = src.index('            if step == 1', start)
    src = src[:start] + """            total += train_step(model, samples, indices, optimizer, scaler, list(trainable.values()))
""" + src[end:]
    src = replace_once(src, '        predict(model, longest[:BATCH])', """        changed = [n for n, p in model.named_parameters() if n in initial
                   and not torch.equal(p.detach().cpu(), initial[n])]
        if not any('lora_' in n for n in changed) or not any('.score.' in n for n in changed):
            raise RuntimeError('試跑未成功更新 LoRA 或分類層')
        predict(model, longest[:BATCH])""")
    src = replace_once(src, 'g10_v6_fold{fold}', 'g10_v6_t4_fold{fold}')
    src = replace_once(src, 'info = dict(fold=fold,', """info = dict(method='qlora_nf4_fp16', double_quant=True, bitsandbytes=bnb.__version__,
                gpu=torch.cuda.get_device_name(), fold=fold,""")
    cells[3].source = src + '\n\n\n' + getsource(load_nf4).rstrip()
    load = cells[7].source
    start = load.index('base = AutoModelForSequenceClassification.from_pretrained(')
    end = load.index('model.print_trainable_parameters()', start)
    cells[7].source = load[:start] + "model = load_nf4(tokenizer, LABELS)\n" + load[end:]
    cells[8].source = """## 4. 選擇是否訓練這一折
看見「試跑成功」後，依預估時間和額度決定是否繼續。要正式訓練才將下方改為 `RUN_FULL = True`，**只執行最後一格**。約 270 次更新，完成後驗證 540 篇。中斷無法續跑。

若未自動下載，從左側檔案面板取回 `/content/g10_v6_t4_fold1.zip`。確認下載後請中斷並刪除執行階段。"""
    for c in cells:
        if c.cell_type == 'code':
            compile(c.source, c.id, 'exec')
            c.outputs, c.execution_count = [], None
    nb.validate(book)
    return book


if __name__ == '__main__':
    nb.write(build(), TARGET)
    print(TARGET)
