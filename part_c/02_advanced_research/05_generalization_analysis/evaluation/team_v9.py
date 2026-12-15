"""Offline comparison of A/B features using the existing V9 Word evaluation protocol."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import PUB, require, write
from evaluate import load_s3, paired
from evaluate_v5 import COLS, read_features, ROOT
from joint import votes
from relative_style import fit_style
from run_round import batches, job_inputs
from simulate_submission import cached_scores
from v9 import fit_v9_views, transform_v9, v9_evidence, v9_match
from v9_study import matched_batches, CONTROL, SEEDS


def variants(original, jobs):
    require(len(jobs) > 0 and set(jobs) <= {'A','B'}, '請使用 A 或 B 的完整 CSV')
    out = {'Word': original}
    for name, features in sorted(jobs.items()):
        require(features.shape == (len(original), len(COLS)), 'Feature shape mismatch')
        out['plus_'+name] = np.column_stack((original,features))
        out['replace_'+name] = np.column_stack((original[:,:-len(COLS)],features))
    if len(jobs) == 2:
        out['plus_AB'] = np.column_stack((original,jobs['A'],jobs['B']))
    return out


def run(paths):
    data, labels, _ = load_s3()
    jobs = job_inputs(paths,data.id)
    ids, order, p3, margins, x = cached_scores('v5')
    require(ids.equals(pd.Index(data.id)) and np.array_equal(labels,order),'Unaligned V5 cache')
    np.testing.assert_array_equal(x[:,-len(COLS):],read_features(ROOT/'local/g10_qwen_features.csv',ids))
    designs = variants(x,jobs)
    base = votes(p3,margins)['blend']
    text = data.text.to_numpy()
    rows, full = [], []
    for f, valid in data.groupby('fold'):
        tr = data[data.fold != f]
        require(set(tr.prompt_id).isdisjoint(valid.prompt_id), 'Prompt overlap')
        t,v = tr.index,valid.index
        models = {k:fit_style(m[t],tr.model.to_numpy(),tr.prompt_id.to_numpy(),labels)
                  for k,m in designs.items()}
        views = fit_v9_views(text[t],tr.prompt_id.to_numpy(),confirm_chars=False)
        word,_ = transform_v9(views,text[v])

        def batch(idx, independent=False):
            pos = v.get_indexer(idx)
            require((pos >= 0).all(),'Rows outside the held-out fold')
            first,inv,groups,_ = v9_evidence(text[idx],word[pos],None,None,len(labels))
            if independent:
                groups = np.full_like(groups,-1)
            pred = {}
            for name,m in designs.items():
                p = v9_match(models[name],m[idx],base[idx],first,inv,groups)
                require((p>=0).all() and np.allclose(p.sum(1),1),'Invalid posterior')
                pred[name] = labels[p.argmax(1)]
            return pd.DataFrame(pred,index=idx)

        def grade(case,seed,block):
            require(block.index.is_unique, 'Repeated row')
            if case in ('full','single') or case.startswith('fixed_'):
                require(set(v)==set(block.index),'Incomplete coverage')
            y = valid.loc[block.index,'model']
            require(set(y)==set(labels),'Missing label')
            rows.append(dict(case=case,seed=seed,fold=f,rows=len(y),
                             **{k:ba(y,block[k]) for k in block}))
            if case=='full':
                full.append(block)

        grade('single',0,batch(v.to_numpy(),independent=True))
        for case,seed,sub in batches(valid,labels):
            grade(case,seed,batch(sub.index.to_numpy()))
        for n in CONTROL:
            for seed in SEEDS:
                parts = matched_batches(valid,n,seed+f*100+20000)
                grade(f'fixed_{n}',seed,pd.concat([batch(idx) for idx in parts]))
        print(f'fold {f} done',flush=True)

    scores = pd.DataFrame(rows)
    keys = ['case','seed','fold','rows']
    previous = pd.read_csv(PUB/'v9_folds.csv')
    merged = scores.merge(previous[keys+['Word']],on=keys,validate='1:1',suffixes=('','_old'))
    require(len(merged)==180 and len(scores)==185,'Missing benchmark cases')
    np.testing.assert_allclose(merged.Word,merged.Word_old,atol=1e-8)
    np.testing.assert_allclose(scores.loc[scores.case.eq('single'),'Word'],
                               previous.loc[previous.case.eq('full'),'Row'],atol=1e-8)
    pred = pd.concat(full).sort_index()
    require(pred.index.equals(data.index),'Missing OOF rows')
    with np.load(Path(__file__).resolve().parents[1]/'private/v9_oof.npz',allow_pickle=False) as z:
        require(np.array_equal(z['ids'],data.id) and np.array_equal(z['labels'],labels),'Bad V9 order')
        np.testing.assert_array_equal(pred.Word,labels[z['Word'].argmax(1)])
    summary = scores.groupby('case',sort=False)[list(designs)].mean().reset_index()
    comparisons = [('Word', k) for k in designs if k!='Word']
    stats = paired(data,pred,comparisons)
    hits = pred.eq(data.model,axis=0)
    stats['rescued'] = [int((~hits[a]&hits[b]).sum()) for a,b in comparisons]
    stats['lost'] = [int((hits[a]&~hits[b]).sum()) for a,b in comparisons]
    prefix = 'team_' + ''.join(sorted(jobs)) + '_v9'
    for suffix,df in [('runs',scores),('summary',summary),('paired',stats)]:
        write(df,PUB/f'{prefix}_{suffix}.csv')
    print(scores.loc[scores.case.eq('full')].round(6).to_string(index=False))
    print(summary.round(6).to_string(index=False))
    print(stats.round(6).to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path,nargs='+')
    run(parser.parse_args().results)
