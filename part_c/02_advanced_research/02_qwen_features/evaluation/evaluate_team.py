"""Read teammates' results without executing notebooks or loading their adapters."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from build_team import JOBS, TEXTS, ROOT
from evaluate import load_s3, paired
from evaluate_v5 import COLS
from evaluate_v6 import read_run
from joint import infer_groups, votes
from relative_style import content_vectors, fit_style, style_scores
from simulate_submission import cached_scores


def read_job(path, ids):
    frame = pd.read_csv(path, dtype={'id':str}, keep_default_na=False)
    expected = {'id', 'input_sha256', *COLS, 'job', 'model_id', 'revision', 'precision'}
    if set(frame) != expected or frame.empty:
        raise ValueError('請提供 A、B 或 Qwen7B 的原始結果檔')
    job = frame.job.iloc[0]
    if job not in JOBS or set(frame.job) != {job}:
        raise ValueError('任務代號錯誤')
    model, revision = JOBS[job]
    if (set(frame.model_id) != {model} or set(frame.revision) != {revision}
            or set(frame.input_sha256) != {sha256(TEXTS.read_bytes()).hexdigest()}
            or frame.precision.nunique() != 1 or frame.precision.iloc[0] not in ('torch.bfloat16','torch.float16')):
        raise ValueError('模型版本、精度或輸入雜湊不符')
    if not frame.id.is_unique or set(frame.id) != set(ids):
        raise ValueError('文章 ID 錯誤或筆數不足')
    x = frame.set_index('id').loc[ids, COLS].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and (x >= 0).all() and (x[:,-2] <= x[:,-1]).all()
            and (x[:,-1] <= 1).all() and np.ptp(x[:,0])>0):
        raise ValueError('特徵數值不合理')
    return job, x


def collect(paths, data, labels):
    jobs, folds = {}, {}
    for path in paths:
        if path.suffix.lower()=='.csv':
            job, x = read_job(path, data.id)
            if job in jobs:
                raise ValueError(f'重複的任務 {job}')
            jobs[job] = x
        elif path.suffix.lower()=='.zip':
            fold, p = read_run(path, data, labels)
            if fold in folds:
                raise ValueError(f'第 {fold} 折重複')
            folds[fold] = p
        else:
            raise ValueError('只接受結果 CSV 或 ZIP')
    return jobs, folds


def feature_sets(v5, jobs):
    features = {'V5':v5}
    for name, x in jobs.items():
        features['V5_'+name] = np.column_stack((v5,x))
    if 'Qwen7B' in jobs:
        # V5 added exactly six Qwen 1.5B columns after the V4 features.
        features['V4_Qwen7B'] = np.column_stack((v5[:,:-len(COLS)],jobs['Qwen7B']))
        if len(jobs)>1:
            features['V5_all'] = np.column_stack([v5]+[jobs[k] for k in sorted(jobs)])
    if {'A','B'}.issubset(jobs):
        features['V5_AB'] = np.column_stack((v5,jobs['A'],jobs['B']))
    return features


def evaluate(paths):
    data, labels, _ = load_s3()
    jobs, folds = collect(paths, data, labels)
    ids, order, p3, margins, v5 = cached_scores('v5')
    assert ids.equals(pd.Index(data.id)) and np.array_equal(labels,order)
    base = votes(p3,margins)['blend']
    features = feature_sets(v5, jobs)
    results, complete = [], []
    for fold, valid in data.groupby('fold'):
        if not jobs and fold not in folds:
            continue
        tr = data[data.fold!=fold]
        assert set(tr.prompt_id).isdisjoint(valid.prompt_id)
        texts = valid.text.tolist()
        groups, vectors = infer_groups(texts), content_vectors(texts)
        scores = {}
        for name,x in features.items():
            fit = fit_style(x[tr.index],tr.model.to_numpy(),tr.prompt_id.to_numpy(),labels)
            scores[name] = style_scores(fit,x[valid.index],base[valid.index],vectors,groups)
        if fold in folds:
            scores['V6'] = folds[fold]
            scores['V5_V6'] = .8*scores['V5'] + .2*scores['V6']
        pred = pd.DataFrame({k:labels[p.argmax(1)] for k,p in scores.items()},index=valid.index)
        complete.append(pred)
        results.append(dict(fold=fold,**{k:balanced_accuracy_score(valid.model,pred[k]) for k in pred}))
    rows = pd.DataFrame(results)
    out = ROOT/'local/team_results'
    out.mkdir(parents=True,exist_ok=True)
    tag = ''.join(sorted(jobs)) + ('_fold' + ''.join(map(str,sorted(folds))) if folds else '')
    rows.to_csv(out/f'scores_{tag}.csv',index=False)
    print(rows.round(5).to_string(index=False))
    predicted = pd.concat(complete).sort_index()
    summaries = []
    for name in predicted:
        if name=='V5':
            continue
        sub = predicted[['V5',name]].dropna()
        selected = data.loc[sub.index]
        stats = paired(selected,sub,[('V5',name)])
        stats['folds'] = selected.fold.nunique()
        stats['rows'] = len(sub)
        summaries.append(stats)
    report = pd.concat(summaries)
    print(report.round(5).to_string(index=False))
    report.to_csv(out/f'paired_{tag}.csv',index=False)
    return rows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('results',nargs='+',type=Path)
    evaluate(p.parse_args().results)
