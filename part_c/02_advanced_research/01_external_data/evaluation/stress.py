"""Sensitivity to wrong clusters. Perturb memberships, keeping cluster sizes fixed."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from evaluate import ROOT, hard, load
from joint import infer_groups, soft_group


def main():
    data, labels, scores = load()
    results = []
    for k, valid in data.groupby('fold'):
        x = scores['blend'][valid.index]
        clean = infer_groups(valid.text.tolist())
        for share in (0, 0.25, 0.5, 1.0):
            for seed in range(10):
                order = np.random.default_rng(100*k + seed).permutation(len(valid))
                j = order[:round(len(valid) * share)]
                noisy = clean.copy()
                noisy[j] = clean[np.roll(j, 1)]
                stats = {}
                for name, pred in [('plain', x.argmax(1)), ('soft', soft_group(x, noisy).argmax(1)),
                                   ('hard', hard(x, noisy))]:
                    stats[name] = balanced_accuracy_score(valid.model, labels[pred])
                results.append(dict(fold=k, share=share, seed=seed, **stats))
    table = pd.DataFrame(results).groupby('share')[['plain','soft','hard']].mean()
    table.to_csv(ROOT / '01_external_data/results/stress.csv', float_format='%.8f')
    print(table)


if __name__ == '__main__':
    main()
