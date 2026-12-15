"""Compare V2 and V3 on the same held-out prompts, including sparse batches."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from calibrate import corrected_log_scores
from evaluate import ROOT, load, paired
from external import predict_external
from joint import infer_groups, scale, soft_group


def main():
    data, labels, scores = load()
    with np.load(ROOT / 'local/g10_external.npz', allow_pickle=False) as state:
        margins = predict_external(data.text.tolist(), state, labels)
    rows, oof = [], []
    for k, valid in data.groupby('fold'):
        train = data.loc[data.fold != k]
        assert set(train.prompt_id).isdisjoint(valid.prompt_id)
        corrected = corrected_log_scores(margins[train.index], train.model.to_numpy(),
                                         margins[valid.index], labels)
        v2 = scores['blend'][valid.index]
        v3 = (v2 + scale(corrected)) / 2
        for cap in (18, 10, 5):
            for seed in range(1 if cap == 18 else 5):
                batch = valid if cap == 18 else valid.groupby('prompt_id').sample(n=cap, random_state=seed)
                assert batch.model.nunique() == len(labels)
                groups = infer_groups(batch.text.tolist())
                pos = valid.index.get_indexer(batch.index)
                pred = pd.DataFrame(index=batch.index)
                for name, x in [('V2', v2[pos]), ('V3', v3[pos])]:
                    pred[name] = labels[x.argmax(1)]
                    pred[name + '_soft'] = labels[soft_group(x, groups).argmax(1)]
                rows.append(dict(fold=k, cap=cap, seed=seed, **{
                    col: balanced_accuracy_score(batch.model, pred[col]) for col in pred}))
                if cap == 18:
                    oof.append(pred)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / '01_external_data/results/v3_folds.csv', index=False, float_format='%.8f')
    print(df[df.cap == 18])
    print(df.groupby('cap').mean())
    pred = pd.concat(oof).loc[data.index]
    recalls = pred.eq(data.model, axis=0).groupby(data.model).mean()
    recalls.to_csv(ROOT / '01_external_data/results/v3_recall.csv', float_format='%.8f')
    print(recalls)
    print(paired(data, pred, pairs=[('V2', 'V3'), ('V2_soft', 'V3_soft')]))


if __name__ == '__main__':
    main()
