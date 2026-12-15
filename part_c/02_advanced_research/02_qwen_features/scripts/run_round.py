"""Local prompt-held-out comparison. No network or Kaggle submission."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from build_team import ROOT
from evaluate import load_s3
from evaluate_team import read_job, feature_sets
from evaluate_v4 import uneven_sample
from joint import infer_groups, votes
from relative_style import content_vectors, fit_style, reliable_groups
from simulate_submission import cached_scores
from v7 import cluster_v7, scores_v7


def batches(valid, labels):
    yield 'full', 0, valid
    for seed in range(5):
        yield 'sparse', seed, valid.groupby('prompt_id').sample(n=5, random_state=seed)
        yield 'uneven', seed, uneven_sample(valid, labels, seed)
        # Additional stress test: each prompt has its own random number of answers.
        rng = np.random.default_rng(1200 + seed)
        chosen = [g.sample(n=int(rng.integers(1,len(g)+1)),random_state=rng)
                  for _, g in valid.groupby('prompt_id')]
        yield 'mixed', seed, pd.concat(chosen).sample(frac=1, random_state=rng)


def job_inputs(paths, ids):
    result = {}
    for path in paths:
        name, x = read_job(path, ids)
        if name in result:
            raise ValueError(f'收到重複的 {name}，請只選一份')
        result[name] = x
    return result


def assess(paths):
    data, labels, _ = load_s3()
    jobs = job_inputs(paths, data.id)
    ids, order, p3, margins, v5 = cached_scores('v5')
    assert ids.equals(pd.Index(data.id)) and np.array_equal(labels,order)
    base = votes(p3, margins)['blend']
    matrices = feature_sets(v5, jobs)
    rows = []
    for fold, valid in data.groupby('fold'):
        tr = data[data.fold != fold]
        assert set(tr.prompt_id).isdisjoint(valid.prompt_id)
        models = {name:fit_style(x[tr.index],tr.model.to_numpy(),tr.prompt_id.to_numpy(),labels)
                  for name,x in matrices.items()}
        for case, seed, batch in batches(valid,labels):
            assert set(batch.model) == set(labels)
            texts = batch.text.tolist()
            old = reliable_groups(content_vectors(texts),infer_groups(texts),len(labels))
            new = cluster_v7(texts)
            idx = batch.index
            row = dict(fold=fold, case=case, seed=seed, rows=len(batch))
            for name,x in matrices.items():
                scores = scores_v7(models[name],None,x[idx],base[idx],old)
                row[name] = balanced_accuracy_score(batch.model, labels[scores.argmax(1)])
                # Isolate grouping and model effects. Change one variable per comparison.
                if name == 'V5':
                    other = scores_v7(models[name],None,x[idx],base[idx],new)
                    row['V7'] = balanced_accuracy_score(batch.model,labels[((scores+other)/2).argmax(1)])
            rows.append(row)
        print(f'已完成第 {fold} 折',flush=True)
    table = pd.DataFrame(rows)
    previous = pd.read_csv(ROOT/'03_clustering_matching/results/v7_folds.csv')
    check = table.merge(previous[['fold','case','seed','V5','consensus']],
                        on=['fold','case','seed'],validate='1:1',suffixes=('','_old'))
    assert len(check)==55 and len(table)==80
    np.testing.assert_allclose(check.V5,check.V5_old,atol=1e-7)
    np.testing.assert_allclose(check.V7,check.consensus,atol=1e-7)
    return table, jobs.keys()


def summarize(table):
    scores = table.drop(columns=['seed','rows']).groupby(['case','fold']).mean()
    delta = scores.sub(scores.V5,axis=0)
    means = scores.groupby(level=0).mean().T
    means['full_wins'] = (delta.loc['full']>1e-8).sum()
    means['full_ties'] = (delta.loc['full'].abs()<=1e-8).sum()
    means['review'] = ((means.full_wins>=3)
                        & (means[['full','sparse','uneven','mixed']] >=
                           means.loc['V5',['full','sparse','uneven','mixed']]-1e-8).all(axis=1))
    return means


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='*')
    parser.add_argument('--downloads',action='store_true')
    args=parser.parse_args()
    if args.downloads:
        for name in ['g10_Qwen7B.csv','g10_A.csv','g10_B.csv']:
            path=Path.home()/'Downloads'/name
            if path.is_file():
                args.csv.append(path)
    print('讀取回傳檔', [p.name for p in args.csv] or '尚無，只重跑 V5 和 V7')
    table, jobs=assess(args.csv)
    summary=summarize(table)
    output=ROOT/'local/team_results'/('round_' + ('_'.join(sorted(jobs)) or 'baseline'))
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/'folds.csv',index=False)
    summary.to_csv(output/'summary.csv',index_label='candidate')
    print(summary.round(5).to_string())
    print('review 代表值得進一步驗證。此程式不提交 Kaggle。',output)
