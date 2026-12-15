"""Evaluate the fixed 80:20 blend on matching, held-out V6 archives. No training on validation rows."""
import argparse
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import LAB, PUB, PRIV, require, write
from evaluate import load_s3, paired
from evaluate_v6 import read_run
from joint import votes
from relative_style import fit_style
from run_round import batches
from simulate_submission import cached_scores
from v9 import fit_v9_views, transform_v9, v9_evidence, v9_match
from v9_study import matched_batches, CONTROL, SEEDS


def read_original(path, fold, data, labels):
    actual, q = read_run(path, data, labels)
    with ZipFile(path) as z:
        meta = json.loads(z.read('run.json'))
        cfg = json.loads(z.read('adapter_config.json'))
    require(actual == fold and meta['batch'] == 2 and meta['effective'] == 16, 'Wrong fold or batch')
    require(cfg['base_model_name_or_path'] == meta['base'] and cfg['task_type'] == 'SEQ_CLS'
            and cfg['peft_type'] == 'LORA' and cfg['r'] == 8 and cfg['lora_alpha'] == 16
            and cfg['lora_dropout'] == .05 and set(cfg['target_modules']) == {'q_proj', 'v_proj'}
            and 'score' in cfg['modules_to_save'], 'Unexpected adapter settings')
    return q


def summarize(valid, predictions, scope):
    require(valid.index.equals(predictions.index) and valid.id.is_unique, 'Repeated or misaligned rows')
    hits = predictions.eq(valid.model, axis=0)
    net = (hits.blend.astype(int) - hits.word.astype(int)).groupby(valid.prompt_id).sum()
    delta = paired(valid, predictions, [('word', 'blend')]).iloc[0]
    return dict(scope=scope, rows=len(valid), prompts=len(net),
                **{k+'_ba':ba(valid.model, predictions[k]) for k in predictions},
                delta_pp=100*delta.oof_delta, lower_pp=100*delta.lower, upper_pp=100*delta.upper,
                rescued=int((~hits.word & hits.blend).sum()), lost=int((hits.word & ~hits.blend).sum()),
                prompts_up=int((net>0).sum()), prompts_tied=int((net==0).sum()), prompts_down=int((net<0).sum()))


def by_class(valid, predictions):
    hits = predictions.eq(valid.model, axis=0)
    counts = hits.groupby(valid.model).sum()
    counts['support'] = valid.model.value_counts()
    counts['predicted_lora'] = predictions.lora.value_counts().reindex(counts.index, fill_value=0)
    counts['net'] = counts.blend - counts.word
    counts['delta_pp'] = 100 * counts.net / counts.support
    return counts.rename(columns={k: k+'_correct' for k in predictions}).reset_index()


def run(folds):
    require(len(folds) > 0 and len(set(folds)) == len(folds), 'Specify each fold once')
    data, labels, _ = load_s3()
    ids, order, p3, margins, x = cached_scores('v5')
    require(ids.equals(pd.Index(data.id)) and np.array_equal(order, labels), 'Wrong V5 cache')
    base, text = votes(p3, margins)['blend'], data.text.to_numpy()
    with np.load(PRIV/'v9_oof.npz', allow_pickle=False) as saved:
        require(np.array_equal(saved['ids'], ids) and np.array_equal(saved['labels'], labels), 'Wrong V9 cache')
        original = saved['Word']
    rows, stats, full = [], [], []
    for fold in sorted(folds):
        valid, train = data[data.fold == fold], data[data.fold != fold]
        require(valid.prompt_id.nunique()==30 and set(train.prompt_id).isdisjoint(valid.prompt_id), 'Prompt split')
        q = read_original(LAB/f'local/g10_v6_fold{fold}.zip', fold, data, labels)
        t, v = train.index, valid.index
        prompts = train.prompt_id.to_numpy()
        models = fit_style(x[t], train.model.to_numpy(), prompts, labels)
        views = fit_v9_views(text[t], prompts, confirm_chars=False)
        vectors, _ = transform_v9(views, text[v])

        def predict(idx, single=False):
            pos = v.get_indexer(idx)
            require((pos >= 0).all(), 'Row outside validation fold')
            first, inv, groups, _ = v9_evidence(text[idx], vectors[pos], None, None, len(labels))
            if single:
                groups = np.full_like(groups, -1)
            word = v9_match(models, x[idx], base[idx], first, inv, groups)
            if not single and np.array_equal(idx, v):
                np.testing.assert_allclose(word, original[idx], atol=1e-7)
            scores = dict(word=word, lora=q[pos], blend=.8*word + .2*q[pos])
            return pd.DataFrame({k:labels[p.argmax(1)] for k,p in scores.items()}, index=idx)

        def grade(case, seed, block):
            require(block.index.is_unique, 'Duplicate article within case')
            if case in ('single','full') or case.startswith('fixed_'):
                require(set(block.index) == set(v), 'Incomplete coverage')
            y = valid.loc[block.index, 'model']
            require(set(y) == set(labels), 'Missing class')
            rows.append(dict(fold=fold, case=case, seed=seed, rows=len(y),
                             **{k:ba(y, block[k]) for k in block}))
            if case == 'full':
                full.append(block)
                stats.append(summarize(valid, block, f'fold{fold}'))

        grade('single', 0, predict(v.to_numpy(), single=True))
        for case, seed, sub in batches(valid, labels):
            grade(case, seed, predict(sub.index.to_numpy()))
        for n in CONTROL:
            for seed in SEEDS:
                parts = matched_batches(valid, n, seed + fold*100 + 20000)
                grade(f'fixed_{n}', seed, pd.concat([predict(idx) for idx in parts]))
        print('Fold', fold, 'complete', flush=True)

    pooled = pd.concat(full).sort_index()
    stats.append(summarize(data.loc[pooled.index], pooled, 'pooled'))
    require(stats[-1]['prompts'] == 30*len(folds), 'Prompt overlap across validation folds')
    recall = by_class(data.loc[pooled.index], pooled)
    runs = pd.DataFrame(rows)
    keys = ['case','fold','seed','rows']
    old = pd.read_csv(PUB/'team_AB_v9_runs.csv')
    check = runs.merge(old[keys+['Word']], on=keys, validate='1:1')
    require(len(check)==len(runs)==37*len(folds), 'Missing scenarios')
    np.testing.assert_allclose(check.word, check.Word, atol=1e-8)
    by_case = runs.groupby(['fold','case'], sort=False)[['word','lora','blend']].mean().reset_index()
    by_case['delta_pp'] = 100 * (by_case.blend - by_case.word)
    out = 'lora_v9_' + ''.join(map(str, sorted(folds)))
    for suffix, table in [('runs', runs), ('cases', by_case), ('paired', pd.DataFrame(stats)),
                          ('classes', recall)]:
        write(table, PUB/f'{out}_{suffix}.csv')
    print(by_case.round(5).to_string(index=False))
    print(pd.DataFrame(stats).round(6).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folds', nargs='+', type=int, choices=range(5))
    run(parser.parse_args().folds)
