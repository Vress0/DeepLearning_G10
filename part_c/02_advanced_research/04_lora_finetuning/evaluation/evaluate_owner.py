"""Local check of the owner's ModernBERT result without loading any external weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from evaluate import ROOT, load_s3
from evaluate_v9_lora import compare_fold
from owner_modernbert import EPOCHS, FOLD, MODEL, OUTFILE, REVISION, SEED, TRAIN_SHA


def read_probs(path, valid, labels):
    expected = dict(model=MODEL, revision=REVISION, fold=FOLD, seed=SEED,
                    train_sha=TRAIN_SHA, epochs=EPOCHS, steps=270)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(expected) | {'ids', 'labels', 'probs'}:
            raise ValueError('請選取組長的原始 ModernBERT NPZ')
        if any(z[key].item() != value for key, value in expected.items()):
            raise ValueError('版本、訓練設定或折號不符')
        ids = pd.Index(z['ids'])
        if not ids.is_unique or set(ids) != set(valid.id) or not np.array_equal(z['labels'], labels):
            raise ValueError('ID 或類別順序不符')
        p = z['probs']
    if (p.shape != (len(valid), len(labels)) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError('機率數值錯誤')
    return p[ids.get_indexer(valid.id)]


def compare(path):
    data, labels, _ = load_s3()
    valid = data.loc[data.fold == FOLD]
    probs = read_probs(path, valid, labels)
    summary = compare_fold(data, labels, FOLD, probs, 'V9_Word_ModernBERT')
    return summary.assign(modernbert_ba=balanced_accuracy_score(valid.model,labels[probs.argmax(1)]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', default=Path.home()/'Downloads'/OUTFILE)
    path = parser.parse_args().file.expanduser()
    if not path.exists():
        parser.error(f'找不到 {path}，請先下載或指定完整路徑。')
    report = compare(path)
    out = ROOT/'local/team_results/owner_modernbert_fold0.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    r = report.iloc[0]
    print(f'第 0 折 {r.rows} 篇，單模型 {r.modernbert_ba:.2%}，V9 Word {r.v9_ba:.2%}，融合 {r.blend_ba:.2%}')
    print(f'改對 {r.rescued} 篇、改錯 {r.lost} 篇，差值 {100*r.oof_delta:+.2f} 個百分點')
    print(f'題目配對重抽 95% 區間 [{100*r.lower:+.2f}, {100*r.upper:+.2f}] 個百分點。僅為單折探索。')
    print(out)
