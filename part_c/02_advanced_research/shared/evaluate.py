"""Replay CP3 scores on held-out prompts and thinner batches."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

from external import predict_external
from joint import infer_groups, votes, soft_group

ROOT = Path(__file__).resolve().parents[1]
CP3 = ROOT.parent / '01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds'


def load_s3():
    raw = pd.read_csv(ROOT.parent / 'name-that-llm/train.csv').set_index('id')
    oof = pd.read_csv(CP3 / 'cache/oof_stacking.csv').set_index('id')
    assert raw.index.is_unique and oof.index.is_unique
    assert len(oof) == len(raw) == 2699
    data = raw.loc[oof.index].copy()
    folds = pd.read_csv(CP3 / 'fold_source/shared_prompt_folds.csv').set_index('prompt_id').fold
    data['fold'] = data.prompt_id.map(folds)
    assert (data.fold == oof.fold).all() and (data.prompt_id == oof.prompt_id).all()
    assert (data.model == oof.true_model).all()
    labels = pd.read_csv(CP3 / 'results/stacking/confusion_matrix_S3_soft_vote.csv', index_col=0).columns.to_numpy()
    p3 = np.load(CP3 / 'cache/oof_proba_S3_soft_vote.npy')
    assert (labels[p3.argmax(1)] == oof.pred_S3_soft_vote).all()
    return data.reset_index(), labels, p3


def load():
    data, labels, p3 = load_s3()
    with np.load(ROOT / 'local/g10_external.npz', allow_pickle=False) as weights:
        extra = predict_external(data.text.tolist(), weights, labels)
    return data, labels, votes(p3, extra)


def hard(scores, groups):
    pred = scores.argmax(1)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if 2 <= len(idx) <= scores.shape[1]:
            r, c = linear_sum_assignment(-scores[idx])
            pred[idx[r]] = c
    return pred


def evaluate(batch, labels, scores):
    groups = infer_groups(batch.text.tolist())
    result = {'rows': len(batch), 'clusters': len(set(groups)),
              'ARI': adjusted_rand_score(batch.prompt_id, groups)}
    predictions = {}
    for name, matrix in scores.items():
        x = matrix[batch.index]
        for suffix, pred in [('', x.argmax(1)), ('_soft', soft_group(x, groups).argmax(1)),
                             ('_hard', hard(x, groups))]:
            predictions[name + suffix] = labels[pred]
            result[name + suffix] = balanced_accuracy_score(batch.model, labels[pred])
    return result, pd.DataFrame(predictions, index=batch.index)


def paired(data, pred, pairs=None):
    # Resample whole prompts in pairs. Conditional on existing OOF predictions.
    rng = np.random.default_rng(42)
    g, prompts = pd.factorize(data.prompt_id)
    y, labels = pd.factorize(data.model)
    n = len(prompts)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=2000)

    def counts(mask):
        matrix = np.zeros((n, len(labels)))
        np.add.at(matrix, (g[mask], y[mask]), 1)
        return matrix

    support = counts(np.ones(len(data), dtype=bool))
    denom = boot @ support
    assert (denom > 0).all()
    samples, observed = {}, {}
    for col in pred:
        hits = counts((pred[col] == data.model).to_numpy())
        samples[col] = ((boot @ hits) / denom).mean(axis=1)
        observed[col] = (hits.sum(0) / support.sum(0)).mean()
    out = []
    for a, b in pairs or [('S3', 'blend'), ('S3', 'S3_soft'), ('S3', 'blend_soft'),
                 ('blend', 'blend_soft'), ('blend_soft', 'blend_hard')]:
        low, high = np.quantile(samples[b] - samples[a], [0.025, 0.975])
        out.append(dict(base=a, candidate=b, oof_delta=observed[b] - observed[a],
                        lower=low, upper=high))
    return pd.DataFrame(out)


def main():
    data, labels, scores = load()
    results, complete = [], []
    for k, valid in data.groupby('fold'):
        # True prompts used ONLY to build stress-test batches, never at inference.
        for count in (18, 10, 5):
            for seed in range(1 if count == 18 else 5):
                batch = valid if count == 18 else valid.groupby('prompt_id').sample(n=count, random_state=seed)
                assert batch.model.nunique() == 18
                metrics, preds = evaluate(batch, labels, scores)
                if count == 18:
                    complete.append(preds)
                results.append(dict(fold=k, cap=count, seed=seed, **metrics))
    df = pd.DataFrame(results)
    df.to_csv(ROOT / '01_external_data/results/folds.csv', index=False, float_format='%.8f')
    print(df.groupby('cap').mean().drop(columns=['fold','seed']).T)
    pred = pd.concat(complete).loc[data.index]
    hits = pred.eq(data.model, axis=0)
    by_class = hits.groupby(data.model).mean()
    by_class['change'] = by_class.blend_soft - by_class.S3
    by_class.sort_values('change').to_csv(ROOT / '01_external_data/results/recall.csv', float_format='%.8f')
    comparison = paired(data, pred)
    comparison.to_csv(ROOT / '01_external_data/results/comparison.csv', index=False, float_format='%.8f')
    print(comparison.to_string(index=False))


if __name__ == '__main__':
    main()
