"""Mac-only sensitivity analysis. Never retune the teammate LoRA blend here."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import LAB, PRIV, PUB, inputs, require, validate_split, write
from evaluate import paired
from evaluate_mac import load_gpu
from evaluate_v6 import read_run
from joint import votes
from matching import group_logits, match_probabilities
from relative_style import fit_style
from run_round import batches
from simulate_submission import cached_scores
from v9 import fit_v9_views, transform_v9, v9_evidence
from v9_study import matched_batches, SEEDS, CONTROL

WEIGHTS = (35, 50, 65, 80)
REF = 'style50'


def weighted_scores(style, base, groups, percent):
    if percent not in WEIGHTS or style.shape != base.shape:
        raise ValueError('Unexpected weight or shape')
    w = percent / 100
    return match_probabilities(w * style + (1 - w) * base, groups)


def get_oof(name, field, ds):
    with np.load(PRIV / name, allow_pickle=False) as z:
        require(np.array_equal(z['ids'], ds.d.id) and np.array_equal(z['labels'], ds.labels), 'OOF order')
        p = z[field]
    require(p.shape == (len(ds.d), len(ds.labels)) and (p >= 0).all()
            and np.allclose(p.sum(1), 1), 'Invalid OOF')
    return p


def run():
    ds = inputs()
    ids, labels, p3, margins, x = cached_scores('v5')
    require(ids.equals(pd.Index(ds.d.id)) and np.array_equal(labels, ds.labels), 'Feature order')
    base = votes(p3, margins)['blend']
    word = get_oof('v9_oof.npz', 'Word', ds)
    rq = get_oof('extended_oof.npz', 'Rq', ds)
    m5 = softmax(load_gpu(ds.d, labels, range(5)), axis=1)
    fold0, lora = read_run(LAB/'local/g10_v6_fold0.zip', ds.d, labels)
    require(fold0 == 0, 'Expected the existing fold 0 archive')
    rows, full = [], []
    for fold, valid in ds.d.groupby('fold'):
        tr = ds.d.loc[ds.d.fold != fold]
        t, v = tr.index.to_numpy(), valid.index.to_numpy()
        validate_split(ds, t, v)
        models = fit_style(x[t], tr.model.to_numpy(), ds.groups[t], labels)
        views = fit_v9_views(ds.text[t], ds.groups[t], confirm_chars=False)
        vectors, _ = transform_v9(views, ds.text[v])
        def predict(idx):
            j = valid.index.get_indexer(idx)
            require((j >= 0).all(), 'Not an outer validation row')
            first, inv, groups, _ = v9_evidence(ds.text[idx], vectors[j], None, None, len(labels))
            # Only batches with unique articles are compared in this study.
            require(len(first) == len(idx), 'Repeated article')
            u = idx[first]
            style = group_logits(models, x[u], groups)
            ps = {'style'+str(w): weighted_scores(style, base[u], groups, w)[inv] for w in WEIGHTS}
            for name, other in [('Rq20', rq[idx]), ('M5_20', m5[idx])]:
                ps[name] = .8 * ps[REF] + .2 * other
            if fold == 0:
                ps['LoRA20'] = .8 * ps[REF] + .2 * lora[j]
            if np.array_equal(idx, v):
                np.testing.assert_allclose(ps[REF], word[idx], atol=1e-7)
            return pd.DataFrame({k: p.argmax(1) for k, p in ps.items()}, index=idx)

        def score(case, seed, block):
            require(block.index.is_unique, 'Double counting')
            if case == 'full' or case.startswith('fixed_'):
                require(set(block.index) == set(v), 'Incomplete coverage')
            y = ds.y[block.index]
            require(len(np.unique(y)) == len(labels), 'Missing class')
            rows.append(dict(case=case, seed=seed, fold=fold, rows=len(block),
                             **{k: ba(y, block[k]) for k in block}))
            if case == 'full':
                full.append(block.drop(columns='LoRA20', errors='ignore'))

        for case, seed, sub in batches(valid, labels):
            score(case, seed, predict(sub.index.to_numpy()))
        for n in CONTROL:
            for seed in SEEDS:
                parts = matched_batches(valid, n, seed + fold*100 + 20000)
                score(f'fixed_{n}', seed, pd.concat([predict(idx) for idx in parts]))
        print(f'Completed fold {fold}', flush=True)

    table = pd.DataFrame(rows)
    keys = ['case', 'seed', 'fold', 'rows']
    old = pd.read_csv(PUB/'v9_folds.csv')[keys+['Word']]
    checked = table.merge(old, on=keys, validate='1:1')
    require(len(checked) == len(table) == 180, 'Missing scenarios')
    np.testing.assert_allclose(checked[REF], checked.Word, atol=1e-8)
    pred = pd.concat(full).sort_index()
    require(pred.index.equals(ds.d.index), 'Prediction order')
    predictions = pd.DataFrame({k: labels[pred[k]] for k in pred})
    comparisons = [(REF, k) for k in pred if k != REF]
    stats = paired(ds.d, predictions, comparisons)
    hits = predictions.eq(ds.d.model, axis=0)
    stats['rescued'] = [int((~hits[a] & hits[b]).sum()) for a,b in comparisons]
    stats['lost'] = [int((hits[a] & ~hits[b]).sum()) for a,b in comparisons]
    summary = table.groupby('case',sort=False)[list(pred)].mean().reset_index()
    pilot = table.loc[table.fold==0].groupby('case',sort=False)[[REF, 'LoRA20']].mean().reset_index()
    write(table, PUB/'owner_weight_runs.csv')
    write(summary, PUB/'owner_weights.csv')
    write(stats, PUB/'owner_weight_paired.csv')
    write(pilot, PUB/'owner_lora_fold0.csv')
    for item in [summary, stats, pilot]:
        print(item.round(5).to_string(index=False))


if __name__ == '__main__':
    run()
