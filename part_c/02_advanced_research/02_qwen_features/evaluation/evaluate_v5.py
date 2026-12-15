"""Prepare minimal Colab input and compare frozen Qwen features with V4 on the Mac."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'local/g10_texts.csv'
COLS = ['nll', 'nll_std', 'nll_p90', 'entropy', 'top1', 'top10']


def prepare():
    df = pd.read_csv(ROOT.parent / 'name-that-llm/train.csv', dtype=str,
                     usecols=['id', 'text'], keep_default_na=False)
    if not df.id.is_unique or (df == '').any().any():
        raise ValueError('Expected unique IDs and complete texts')
    INPUT.parent.mkdir(exist_ok=True)
    df[['id', 'text']].to_csv(INPUT, index=False)
    print(INPUT, len(df), sha256(INPUT.read_bytes()).hexdigest())


def read_features(path, ids):
    df = pd.read_csv(path, dtype={'id': str, 'input_sha256': str})
    if set(df.columns) != {'id', 'input_sha256', *COLS}:
        raise ValueError('Unexpected feature columns')
    if not df.id.is_unique or set(df.id) != set(ids):
        raise ValueError('Expected all training IDs exactly once')
    if set(df.input_sha256) != {sha256(INPUT.read_bytes()).hexdigest()}:
        raise ValueError('Input file has changed')
    x = df.set_index('id').loc[ids, COLS].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any() or (x[:, -2] > x[:, -1]).any() or (x[:, -1] > 1).any():
        raise ValueError('Invalid Qwen statistics')
    return x


def compare(path):
    from sklearn.metrics import balanced_accuracy_score
    from evaluate import load_s3, paired
    from simulate_submission import cached_scores
    from relative_style import fit_style, style_scores, content_vectors
    from joint import infer_groups, votes
    from evaluate_v4 import uneven_sample
    data, _, _ = load_s3()
    extra = read_features(path, data.id)
    ids, labels, p3, margins, v4 = cached_scores('v4')
    assert ids.equals(pd.Index(data.id))
    base = votes(p3, margins)['blend']
    rows = []
    oof = pd.DataFrame(index=data.index, columns=['V4_plain', 'V5_plain', 'V4', 'V5'], dtype=object)
    for fold, valid in data.groupby('fold'):
        tr = data[data.fold != fold]
        assert set(tr.prompt_id).isdisjoint(valid.prompt_id)
        fits = {}
        for version, x in [('V4', v4), ('V5', np.column_stack((v4, extra)))]:
            fits[version] = x, fit_style(x[tr.index], tr.model.to_numpy(), tr.prompt_id.to_numpy(), labels)
        batches = [('full', 0, valid)]
        for seed in range(5):
            batches += [('sparse', seed, valid.groupby('prompt_id').sample(n=5, random_state=seed)),
                        ('uneven', seed, uneven_sample(valid, labels, seed))]
        for case, seed, batch in batches:
            idx = batch.index
            texts = batch.text.tolist()
            vectors, groups = content_vectors(texts), infer_groups(texts)
            for grouped in (False, True):
                row = dict(fold=fold, case=case, seed=seed, grouped=grouped)
                for name, (x, models) in fits.items():
                    scores = style_scores(models, x[idx], base[idx], vectors, groups if grouped else None)
                    pred = labels[scores.argmax(1)]
                    row[name] = balanced_accuracy_score(batch.model, pred)
                    if case == 'full':
                        oof.loc[idx, name if grouped else name + '_plain'] = pred
                row['delta'] = row['V5'] - row['V4']
                rows.append(row)
    table = pd.DataFrame(rows)
    print(table.groupby(['case', 'grouped'])[['V4','V5','delta']].mean().round(5))
    print(table[table.case == 'full'].to_string(index=False))
    table.to_csv(path.with_suffix('.comparison.csv'), index=False)
    assert not oof.isna().any().any()
    hits = oof.eq(data.model, axis=0)
    recall = hits.groupby(data.model).mean()
    recall['delta'] = recall.V5 - recall.V4
    recall['rescued'] = (~hits.V4 & hits.V5).groupby(data.model).sum()
    recall['lost'] = (hits.V4 & ~hits.V5).groupby(data.model).sum()
    recall.to_csv(path.with_suffix('.recall.csv'), float_format='%.8f')
    ci = paired(data, oof, [('V4_plain', 'V5_plain'), ('V4', 'V5')])
    ci.to_csv(path.with_suffix('.paired.csv'), index=False, float_format='%.8f')
    print(ci.to_string(index=False))
    print(recall[['V4', 'V5', 'rescued', 'lost']].round(4).to_string())
    print('Total rescued and lost', recall[['rescued','lost']].sum().to_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='?', help='完整 Colab 特徵 CSV。省略時產生輸入檔。')
    args = parser.parse_args()
    if args.csv is None:
        prepare()
    else:
        compare(args.csv)
