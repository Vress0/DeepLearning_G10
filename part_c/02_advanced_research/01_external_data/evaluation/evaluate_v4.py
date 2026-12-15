"""Paired prompt-held-out comparisons with sparse batches and assignment errors."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from calibrate import corrected_log_scores
from evaluate import ROOT, load_s3, paired
from joint import infer_groups, scale, soft_group, votes
from relative_style import (content_vectors, fit_style, reliable_groups,
                            style_scores, within_prompt)
from simulate_submission import cached_scores


def uneven_sample(valid, labels, seed):
    """Vary class frequency and group size, retaining at least six rows of each class."""
    rng = np.random.default_rng(seed)
    fractions = rng.permutation(np.linspace(.2, 1, len(labels)))
    return pd.concat([valid.loc[valid.model == label].sample(frac=fraction, random_state=rng)
                      for label, fraction in zip(labels, fractions)])


def main():
    data, _, _ = load_s3()
    ids, labels, p3, margins, features = cached_scores('v4')
    assert ids.equals(pd.Index(data.id))
    base = votes(p3, margins)['blend']
    results, complete = [], []
    for k, valid in data.groupby('fold'):
        tr = data.loc[data.fold != k]
        assert set(tr.prompt_id).isdisjoint(valid.prompt_id)
        models = fit_style(features[tr.index], tr.model.to_numpy(), tr.prompt_id.to_numpy(), labels)
        u = corrected_log_scores(margins[tr.index], tr.model.to_numpy(), margins[valid.index], labels)
        v3 = (base[valid.index] + scale(u)) / 2
        for cap in (18, 10, 5, 'uneven'):
            for seed in range(1 if cap == 18 else 5):
                if cap == 'uneven':
                    batch = uneven_sample(valid, labels, seed)
                else:
                    batch = valid if cap == 18 else valid.groupby('prompt_id').sample(n=cap, random_state=seed)
                assert batch.model.nunique() == 18
                j = batch.index
                x, v = features[j], base[j]
                plain = style_scores(models, x, v, None, None)
                old = v3[valid.index.get_indexer(j)]
                vectors = content_vectors(batch.text.tolist())
                groups = infer_groups(batch.text.tolist())
                scenarios = [(0, seed)]
                if cap == 18:
                    scenarios.extend((share, r) for share in (.25, .5, 1.) for r in range(10))
                for share, r in scenarios:
                    noisy = groups.copy()
                    perm = np.random.default_rng(100*k+r).permutation(len(j))[:round(len(j)*share)]
                    noisy[perm] = groups[np.roll(perm, 1)]
                    trusted = reliable_groups(vectors, noisy, len(labels))
                    use = trusted >= 0
                    relative = plain.copy()
                    if use.any():
                        scaler, model = models[1]
                        rel = within_prompt(x[use], trusted[use])
                        logits = model.decision_function(scaler.transform(rel).clip(-5, 5))
                        relative[use] = (v[use] + scale(logits)) / 2
                    scores = dict(V3_plain=old, V3=soft_group(old, noisy), V4_plain=plain,
                                  V4_relative=relative, V4=style_scores(models, x, v, vectors, noisy))
                    pred = pd.DataFrame({key: labels[a.argmax(1)] for key, a in scores.items()}, index=j)
                    if cap == 18 and share == 0:
                        complete.append(pred)
                    metrics = {key: balanced_accuracy_score(batch.model, pred[key]) for key in pred}
                    results.append(dict(fold=k, cap=cap, shuffled=share, seed=r, accepted=use.mean(), **metrics))
    table = pd.DataFrame(results)
    table.to_csv(ROOT / '01_external_data/results/v4_folds.csv', index=False, float_format='%.8f')
    print(table.drop(columns=['fold','seed']).groupby(['cap','shuffled']).mean().round(5).to_string())
    pred = pd.concat(complete).loc[data.index]
    recall = pred.eq(data.model, axis=0).groupby(data.model).mean()
    recall['change'] = recall.V4 - recall.V3
    recall.to_csv(ROOT / '01_external_data/results/v4_recall.csv', float_format='%.8f')
    print(recall.round(4).to_string())
    for version in ['V3', 'V4']:
        print(pd.crosstab(data.model, pred[version]).loc[
            ['gemini-3.7-flash','gemini-3.8-flash'], ['gemini-3.7-flash','gemini-3.8-flash']])
    ci = paired(data, pred, pairs=[('V3_plain','V4_plain'), ('V3','V4')])
    ci.to_csv(ROOT / '01_external_data/results/v4_comparison.csv', index=False, float_format='%.8f')
    print(ci)


if __name__ == '__main__':
    main()
