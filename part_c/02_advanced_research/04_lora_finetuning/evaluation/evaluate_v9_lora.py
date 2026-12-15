"""Compare a held-out V6 LoRA archive with the matching V9 Word fast OOF rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from evaluate import load_s3, paired
from evaluate_v6 import read_run


ROOT = Path(__file__).resolve().parents[2]


def compare(archive, expected_fold, *, t4=False):
    data, labels, _ = load_s3()
    fold, lora = read_run(archive, data, labels, t4=t4)
    if fold != expected_fold:
        raise ValueError(f'預期第 {expected_fold} 折，收到第 {fold} 折')
    return compare_fold(data, labels, fold, lora, 'V9_Word_QLoRA_T4' if t4 else 'V9_Word_V6')


def compare_fold(data, labels, fold, auxiliary, name):
    """Compare fixed 80:20 predictions in the same held-out fold and label order."""
    valid = data.loc[data.fold == fold]
    with np.load(ROOT / '05_generalization_analysis/private/v9_oof.npz', allow_pickle=False) as cache:
        ids = pd.Index(cache['ids'])
        if (not ids.is_unique or set(ids) != set(data.id)
                or not np.array_equal(cache['labels'], labels)):
            raise ValueError('V9 文章 ID 或類別順序與 V6 不一致')
        word = cache['Word'][ids.get_indexer(valid.id)]
    if (word.shape != auxiliary.shape or not np.isfinite(word).all()
            or (word < 0).any() or not np.allclose(word.sum(1), 1)):
        raise ValueError('V9 機率不合法')
    if (not np.isfinite(auxiliary).all() or (auxiliary < 0).any()
            or not np.allclose(auxiliary.sum(1), 1, atol=1e-5)):
        raise ValueError('第二個分類器的機率不合法')
    # Freeze the original 80:20 blend before evaluating any further folds.
    blend = 0.8 * word + 0.2 * auxiliary
    pred = pd.DataFrame({'V9_Word': labels[word.argmax(1)],
                         name: labels[blend.argmax(1)]}, index=valid.index)
    result = paired(valid, pred, [('V9_Word', name)])
    hits = pred.eq(valid.model, axis=0)
    return result.assign(fold=fold, rows=len(valid),
                         v9_ba=balanced_accuracy_score(valid.model, pred.V9_Word),
                         blend_ba=balanced_accuracy_score(valid.model, pred[name]),
                         rescued=int((~hits.V9_Word & hits[name]).sum()),
                         lost=int((hits.V9_Word & ~hits[name]).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--t4', action='store_true', help='只接受第 1 折 NF4 + FP16 實驗')
    args = parser.parse_args()
    summary = compare(args.archive, args.fold, t4=args.t4)
    method = 't4' if args.t4 else 'v6'
    target = ROOT / 'local/team_results' / f'v9word_{method}_fold{args.fold}.csv'
    target.parent.mkdir(exist_ok=True, parents=True)
    summary.to_csv(target, index=False)
    print(summary.round(5).to_string(index=False))
    print(target)
