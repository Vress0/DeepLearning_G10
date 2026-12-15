"""Package only trained weights and build an independent Kaggle notebook."""
import json
from pathlib import Path
from zipfile import ZipFile

import nbformat as nb
import torch
from safetensors.torch import load, save_file
from v9_lora_inference import V9L_FILE, V9L_REV, v9l_read, v9l_sha

LAB = Path(__file__).resolve().parents[2]
OUT = LAB/'local/v9_ship'
PACK = OUT/'weights'
TARGET = LAB/'06_kaggle_submission/notebooks/g10_v9_word_lora.ipynb'
WORD = LAB/'06_kaggle_submission/notebooks/g10_v9_word.ipynb'
WORD_SHA = 'c3b2df9d9a4db4f3d8c2f78284fb0d37e817dfb5007392fa9407d20abf248e70'


def package():
    from lora_v9 import load_s3, read_original
    data, labels, _ = load_s3()
    all_weights = {}
    adapters = []
    for fold in range(5):
        path = LAB/f'local/g10_v6_fold{fold}.zip'
        read_original(path,fold,data,labels)
        with ZipFile(path) as z:
            meta = json.loads(z.read('run.json'))
            if meta['revision']!=V9L_REV or meta['adapter_sha256'] in adapters:
                raise ValueError('Wrong base or duplicate fold')
            adapters.append(meta['adapter_sha256'])
            raw = load(z.read('adapter_model.safetensors'))
        short = {k.removeprefix('base_model.model.'):v for k,v in raw.items()}
        expected = {'score.weight':(18,3584)}
        for i in range(28):
            for proj,size in [('q',3584),('v',512)]:
                key = f'model.layers.{i}.self_attn.{proj}_proj.lora_'
                expected[key+'A.weight'] = (8,3584)
                expected[key+'B.weight'] = (size,8)
        if set(expected)!=set(short) or len(raw)!=113:
            raise ValueError('Unexpected adapter keys')
        for key,val in short.items():
            if tuple(val.shape)!=expected[key] or val.dtype!=torch.float32 or not torch.isfinite(val).all():
                raise ValueError(key)
            all_weights[f'fold{fold}.{key}']=val
    PACK.mkdir(parents=True,exist_ok=True)
    meta = dict(revision=V9L_REV,folds='0,1,2,3,4',labels=json.dumps(list(labels)),alpha_over_rank='2')
    path = PACK/V9L_FILE
    if not path.exists():
        temp = path.with_suffix('.tmp')
        save_file(all_weights,str(temp),metadata=meta)
        temp.replace(path)
    fingerprint = v9l_sha(path)
    old = v9l_read(PACK,fingerprint,labels)
    for fold,w in enumerate(old):
        if not all(torch.equal(all_weights[f'fold{fold}.{k}'],v) for k,v in w.items()):
            raise ValueError('Pack differs from source. Use a new dataset version.')
    return fingerprint


def build(fingerprint):
    if v9l_sha(WORD)!=WORD_SHA:
        raise ValueError('V9 Word has changed')
    book = nb.read(WORD,4)
    cells = book.cells
    cells[0].source = cells[0].source.replace('G10 V9 Word 詞彙分群與軟匹配',
        'G10 V9 Word + Qwen2.5-7B LoRA').replace('這是 CP3 結束後的獨立候選。',
        '本版另外加入 [Qwen2.5-7B 基礎模型 v1](https://www.kaggle.com/models/qwen-lm/qwen2.5/Transformers/7b/1) 和私人輸入 g10_v9_lora5.safetensors。使用 GPU，關閉網路。'
        '五折分別以官方訓練集中的 120 題訓練兩輪。每篇測試文章取五組機率平均，占 20%，其餘 80% 來自下述 V9 Word。無須測試標籤或預測快取。\n\n')
    line = 'pred = decode_labels(combined.argmax(1))'
    assert cells[21].source.count(line)==1
    cells[21].source = cells[21].source.replace(line,
        'combined = v9l_mix(combined, lora7_probs)\n'+line)
    cells[25].source = cells[25].source.replace('"model": "G10 V9 Word",',
        '"model": "G10 V9 Word + five LoRA adapters", "lora7": lora7_log,')
    src = (LAB/'04_lora_finetuning/models/v9_lora_inference.py').read_text()
    cells[8:8]=[
        nb.v4.new_markdown_cell('## 3a. 離線核對五折權重，先完成 7B 推論並釋放顯存',id='v9l-text'),
        nb.v4.new_code_cell(src,id='v9l-source'),
        nb.v4.new_code_cell(
            "lora7_probs, lora7_log = v9l_run(test.text.tolist(), MODEL_ORDER, '/kaggle/input',\n"
            f"                                 '{fingerprint}')\n"
            "assert lora7_probs.shape == (n_te,18) and not NET_ATTEMPTS\n"
            "print(lora7_log)",id='v9l-run')]
    for c in cells:
        if c.cell_type=='code':
            assert not c.outputs and c.execution_count is None
            compile(c.source,c.id,'exec')
    nb.validate(book)
    return book


if __name__=='__main__':
    sha = package()
    nb.write(build(sha), TARGET)
    print(TARGET.name, V9L_FILE, sha)
