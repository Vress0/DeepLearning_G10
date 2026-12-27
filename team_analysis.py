"""Recompute Checkpoint 4 length strata. No GPU, network, or original text needed."""
import csv
import pathlib
from collections import Counter

BASE = pathlib.Path(__file__).resolve().parent
OUT = BASE / 'checkpoint4/results/length_comparison.csv'

def read(path):
    with (BASE / path).open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))

def indexed(rows, key, n):
    data = {r[key]: r for r in rows}
    assert len(data) == len(rows) == n
    return data

def evaluate():
    features = indexed(read('part_b_eda/outputs/checkpoint2_length_features.csv'), 'id', 2699)
    folds = indexed(read('part_a/checkpoint3/results/shared_prompt_folds.csv'), 'prompt_id', 150)
    predictions = indexed(read('evidence/ensemble_probabilities.csv'), 'id', 2699)
    history = read('part_c/02_advanced_research/05_generalization_analysis/results/accuracy_length.csv')
    assert features.keys() == predictions.keys()
    labels = [k[2:] for k in next(iter(predictions.values())) if k.startswith('C_')]
    assert len(labels) == 18
    bins = [(36,64), (65,101), (102,157), (158,274)]
    groups = [Counter() for _ in bins]
    for key, r in predictions.items():
        meta = features[key]
        assert all(meta[k] == r[k] for k in ('model', 'prompt_id'))
        assert folds[r['prompt_id']]['fold'] == r['fold']
        words = int(meta['word_count'])
        group = groups[next(i for i,(lo,hi) in enumerate(bins) if lo <= words <= hi)]
        c = [float(r['C_' + k]) for k in labels]
        d = [float(r['D54_' + k]) for k in labels]
        mix = [.8*a + .2*b for a,b in zip(c,d)]
        hc, hd, hm = (labels[p.index(max(p))] == r['model'] for p in (c, d, mix))
        group.update(changed_both_wrong=not hc and not hm and c.index(max(c)) != mix.index(max(mix)), n=1,c=hc,d=hd,combined=hm,rescued=hm and not hc,lost=hc and not hm,
                     both=hc and hd,only_c=hc and not hd,only_d=hd and not hc,neither=not hc and not hd)
    result = []
    for (lo,hi),g in zip(bins,groups):
        assert g['combined'] - g['c'] == g['rescued'] - g['lost']
        rec = dict(lo=lo,hi=hi,**g)
        for s in ('S3','V8'):
            row, = [r for r in history if r['unit']=='word_count' and r['classifier']==s and int(r['lo'])==lo]
            assert int(row['n'])==g['n'] and int(row['hi'])==hi
            rec[s+'_pct']=f"{100*float(row['accuracy']):.2f}"
        for s in ('c','d','combined'):
            rec[s+'_pct']=f"{100*g[s]/g['n']:.2f}"
        result.append({k:str(v) for k,v in rec.items()})
    assert sum(g['changed_both_wrong'] for g in groups)==38
    assert [sum(g[k] for g in groups) for k in ('n','rescued','lost')] == [2699,46,43]
    return result

def verify():
    rows = evaluate()
    assert rows == read(OUT), 'Length audit differs from the archived table'
    print('Length analysis verified: 2699 IDs, four word-count strata, +46 / -43.')

if __name__ == '__main__':
    if not (BASE / 'evidence/ensemble_probabilities.csv').exists():
        raise SystemExit('Row-level predictions are private. Use python3 check_results.py for the public analysis.')
    verify()
