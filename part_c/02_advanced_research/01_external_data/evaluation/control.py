"""Same feature map and learner trained only on each official training partition."""
import numpy as np
import pandas as pd

from evaluate import ROOT, evaluate, load
from external import features, predict_external, make_classifier
from joint import votes


def main():
    data, labels, original = load()
    rows = []
    for k, valid in data.groupby('fold'):
        train = data[data.fold != k]
        assert not set(train.prompt_id).intersection(valid.prompt_id)
        state = {}
        x = features(train.text.tolist(), state, fit=True)
        clf = make_classifier().fit(x, train.model.to_numpy())
        state.update(labels=clf.classes_, weights=clf.coef_, bias=clf.intercept_)
        svm = predict_external(valid.text.tolist(), state, labels)
        p3 = np.exp(original['S3'][valid.index])
        score = votes(p3, svm)
        matrices = {'official_svm': score['external'], 'control_blend': score['blend']}
        metrics, _ = evaluate(valid.reset_index(drop=True), labels, matrices)
        rows.append(dict(fold=k, **metrics))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / '01_external_data/results/control.csv', index=False, float_format='%.8f')
    print(result.mean())


if __name__ == '__main__':
    main()
