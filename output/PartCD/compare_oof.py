"""Compare Part C with D using saved OOF probabilities only. Never produces a submission."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba, f1_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
LAB = ROOT / 'part_c/02_advanced_research'
D = ROOT / 'partD/outputs'
DEFAULT_D = D / 'phase5/phase5_4_nested_probability_fusion/outer_oof_probabilities.npz'
for path in [LAB / 'shared', *sorted(LAB.glob('0[1-6]_*/*')), LAB / 'local/deps']:
    if path.name in ('shared', 'models', 'features', 'analysis', 'evaluation', 'scripts', 'builders', 'deps'):
        sys.path.append(str(path))
from evaluate import paired, load_s3
from inputs import PRIV, require
from lora_v9 import read_original


def check_prob(p):
    require(p.shape == (2699, 18) and np.isfinite(p).all() and (p >= 0).all() and
            (p <= 1).all() and np.allclose(p.sum(1), 1, rtol=0, atol=1e-5), 'Invalid probability array')
    return p


def reorder(actual, expected):
    a, b = pd.Index(actual), pd.Index(expected)
    require(a.is_unique and b.is_unique and set(a) == set(b), 'Duplicate or missing IDs/classes')
    return a.get_indexer(b)


def load_c(data, labels):
    with np.load(PRIV / 'v9_oof.npz', allow_pickle=False) as z:
        w = z['Word'][reorder(z['ids'], data.id)][:, reorder(z['labels'], labels)]
    q = np.empty_like(w, dtype=float)
    for k, valid in data.groupby('fold'):
        q[valid.index] = read_original(LAB / f'local/g10_v6_fold{k}.zip', k, data, labels)
    return check_prob(.8 * check_prob(w) + .2 * check_prob(q))


def load_d_frozen(data, labels):
    base = D / 'phase3/frozen_embedding'
    prefix = base / 'predictions/frozen_embedding_oof'
    rows = pd.read_csv(str(prefix) + '_predictions.csv', dtype={'id': str})
    scores = pd.read_csv(str(prefix) + '_probabilities.csv')
    rows = rows.iloc[reorder(rows.id, data.id)].reset_index(drop=True)
    scores = scores.iloc[reorder(scores.row_index, rows.row_index)].reset_index(drop=True)
    require(rows.prompt_id.equals(data.prompt_id) and rows.true_model.equals(data.model)
            and scores.true_model.equals(data.model), 'D metadata mismatch')
    columns = ['prob_' + label for label in labels]
    require(set(columns) == {k for k in scores if k.startswith('prob_')}, 'D class mismatch')
    p = check_prob(scores[columns].to_numpy(float))
    require(np.array_equal(labels[p.argmax(1)], rows.predicted_model), 'D probability order mismatch')
    # Phase 3 does not store per-row fold IDs. Verify against the published per-fold metrics.
    ref = pd.read_csv(base / 'results/frozen_embedding_fold_scores.csv').set_index('fold')
    for f, v in data.groupby('fold'):
        pred = rows.predicted_model.loc[v.index]
        np.testing.assert_allclose([ba(v.model, pred), f1_score(v.model, pred, average='macro'), len(v)],
            ref.loc[f+1, ['balanced_accuracy', 'f1_macro', 'n_valid']].to_numpy(), atol=1e-9)
    return p


def load_d_nested(path, data, labels):
    with np.load(path, allow_pickle=False) as z:
        ix = reorder(z['row_ids'].astype(str), data.id)
        col = reorder(z['class_order'].astype(str), labels)
        require(np.array_equal(z['prompt_ids'][ix], data.prompt_id) and
                np.array_equal(z['outer_fold'][ix], data.fold + 1), 'D prompt/fold mismatch')
        def matrix(key):
            return check_prob(z[key][ix][:, col].astype(float))
        p = matrix('fusion_probabilities')
        w = z['selected_deberta_weight_per_row'][ix].reshape(-1, 1)
        require(np.isfinite(w).all() and (w >= 0).all() and (w <= 1).all(), 'Invalid D weights')
        for f in range(5):
            require(np.unique(w[data.fold.to_numpy() == f]).size == 1, 'Inconsistent weight within fold')
        np.testing.assert_allclose(p, w * matrix('deberta_c2_probabilities') +
                                   (1 - w) * matrix('tfidf_word_char_c4_probabilities'), atol=1e-6)
        return p


def compare(data, labels, c, d):
    weights = [0, .05, .10, .20, .50, 1.]
    pred = pd.DataFrame({w: labels[check_prob((1-w)*c + w*d).argmax(1)] for w in weights})
    hit = pred.eq(data.model, axis=0)
    ci = paired(data, pred, [(0, w) for w in weights]).set_index('candidate')
    rows = []
    for w in weights:
        fold = {f'fold{f}_ba_pct': 100*ba(v.model, pred.loc[v.index,w]) for f,v in data.groupby('fold')}
        rows.append(dict(d_pct=round(w*100), c_pct=100-round(w*100),
                         pooled_ba_pct=100*ba(data.model, pred[w]),
                         macro_f1_pct=100*f1_score(data.model, pred[w], average='macro'),
                         delta_pp=100*ci.loc[w,'oof_delta'], low95_pp=100*ci.loc[w,'lower'],
                         high95_pp=100*ci.loc[w,'upper'], rescued=(~hit[0]&hit[w]).sum(),
                         lost=(hit[0]&~hit[w]).sum(), **fold))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--phase3-frozen', action='store_true', help='Use only D Phase 3 DeBERTa, not Phase 5 fusion')
    source.add_argument('--phase5', type=Path, default=DEFAULT_D, help='D Phase 5.4 outer_oof_probabilities.npz')
    args = parser.parse_args()
    if not args.phase3_frozen and not args.phase5.is_file():
        parser.error(f'Missing Phase 5.4 file: {args.phase5}. Use --phase3-frozen only for the older single model.')
    data, labels, _ = load_s3()
    require(data.prompt_id.nunique() == 150 and data.groupby('prompt_id').fold.nunique().max() == 1
            and set(data.fold) == set(range(5)) and set(data.model) == set(labels), 'Invalid common folds')
    c = load_c(data, labels)
    d = load_d_frozen(data, labels) if args.phase3_frozen else load_d_nested(args.phase5, data, labels)
    result = compare(data, labels, c, d)
    tag = 'phase3_frozen' if args.phase3_frozen else 'phase5_nested'
    print(tag, 'Exploratory OOF results only. Paired 95% intervals resample prompts, 2000 draws.')
    print(result.round(4).to_string(index=False))
    result.to_csv(OUT / f'c_plus_d_{tag}.csv', index=False, float_format='%.8f')
