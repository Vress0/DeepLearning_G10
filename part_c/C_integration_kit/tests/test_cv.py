import numpy as np
import pandas as pd

from conftest import CP2_FOLDS, needs_cp2, needs_train, synthetic_corpus
from stylo_kit.cv import iter_fold_splits, load_cp2_folds, make_outer_folds


@needs_train
@needs_cp2
def test_outer_folds_identical_to_cp2(train_df):
    fold = make_outer_folds(train_df.prompt_id)
    saved = pd.read_csv(CP2_FOLDS)
    assert (saved.id.to_numpy() == train_df.id.to_numpy()).all()
    assert (saved.fold.to_numpy() == fold).all()


@needs_cp2
def test_load_cp2_folds_aligns_by_id():
    saved = pd.read_csv(CP2_FOLDS)
    shuffled = saved.sample(frac=1.0, random_state=0)
    assert (load_cp2_folds(CP2_FOLDS, shuffled.id) == shuffled.fold.to_numpy()).all()


def test_fold_splits_respect_prompt_groups():
    df = synthetic_corpus(n_prompts=20)
    g = df.prompt_id.to_numpy()
    fold = make_outer_folds(g)
    seen_val = []
    for s in iter_fold_splits(g, fold):
        assert set(s.fit_idx) | set(s.es_idx) == set(s.train_idx)
        assert not set(s.fit_idx) & set(s.es_idx)
        for a, b in [(s.train_idx, s.val_idx), (s.fit_idx, s.es_idx), (s.es_idx, s.val_idx)]:
            assert not set(g[a]) & set(g[b])
        seen_val.extend(s.val_idx)
    assert sorted(seen_val) == list(range(len(df)))
