"""Paired comparison against V5 under the same batch scenarios and prompt splits."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score
from evaluate import load_s3, paired, ROOT
from evaluate_v4 import uneven_sample
from joint import votes, infer_groups
from relative_style import fit_style, reliable_groups, content_vectors
from simulate_submission import cached_scores
from v7 import cluster_v7, calibrators, scores_v7


def main():
    data, _, _ = load_s3()
    ids, labels, p3, margins, x = cached_scores('v5')
    assert ids.equals(pd.Index(data.id))
    base = votes(p3, margins)['blend']
    rows, complete = [], []
    for k, valid in data.groupby('fold'):
        train = data.loc[data.fold != k]
        assert set(train.prompt_id).isdisjoint(valid.prompt_id)
        inputs = x[train.index], train.model.to_numpy(), train.prompt_id.to_numpy(), labels
        models = fit_style(*inputs)
        cal = calibrators(*inputs)
        batches = [('full', 0, valid)]
        for seed in range(5):
            batches.extend([('sparse', seed, valid.groupby('prompt_id').sample(n=5, random_state=seed)),
                            ('uneven', seed, uneven_sample(valid, labels, seed))])
        for case,seed,b in batches:
            texts = b.text.tolist()
            old = reliable_groups(content_vectors(texts), infer_groups(texts), len(labels))
            new = cluster_v7(texts)
            row = dict(fold=k,case=case,seed=seed)
            predictions = pd.DataFrame(index=b.index)
            for name,groups in [('old',old),('new',new)]:
                separate = np.where(groups>=0, groups, -1-np.arange(len(b)))
                row[name+'_ari'] = adjusted_rand_score(b.prompt_id,separate)
                row[name+'_coverage'] = (groups>=0).mean()
            group_probs = []
            for ver,gr,c in [('V5',old,None),('groups',new,None),('calibration',old,cal),('V7',new,cal)]:
                probs = scores_v7(models,c,x[b.index],base[b.index],gr)
                assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
                if c is None:
                    group_probs.append(probs)
                predictions[ver] = labels[probs.argmax(1)]
                row[ver] = balanced_accuracy_score(b.model, predictions[ver])
            predictions['consensus'] = labels[np.mean(group_probs,axis=0).argmax(1)]
            row['consensus'] = balanced_accuracy_score(b.model, predictions['consensus'])
            if case=='full':
                complete.append(predictions)
            rows.append(row)
    results = pd.DataFrame(rows)
    previous = pd.read_csv(ROOT/'02_qwen_features/results/v5_folds.csv').query('grouped')
    merged = results.merge(previous, on=['fold','case','seed'], validate='1:1',suffixes=('','_prior'))
    assert len(merged)==len(results)==55 and np.allclose(merged.V5,merged.V5_prior)
    print(results.groupby('case').mean().round(5).to_string())
    print(results[results.case=='full'].round(5).to_string(index=False))
    pred = pd.concat(complete).loc[data.index]
    comparison = paired(data,pred,[('V5',name) for name in pred if name != 'V5'])
    print(comparison.to_string(index=False))
    results.to_csv(ROOT/'03_clustering_matching/results/v7_folds.csv',index=False,float_format='%.8f')
    comparison.to_csv(ROOT/'03_clustering_matching/results/v7_comparison.csv',index=False,float_format='%.8f')
    pred.eq(data.model,axis=0).groupby(data.model).mean().to_csv(ROOT/'03_clustering_matching/results/v7_recall.csv',float_format='%.8f')


if __name__ == '__main__':
    main()
