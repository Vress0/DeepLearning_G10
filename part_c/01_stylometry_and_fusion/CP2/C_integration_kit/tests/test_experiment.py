import numpy as np

from conftest import synthetic_corpus
from stylo_kit import extract_raw
from stylo_kit.cv import make_outer_folds
from stylo_kit.experiment import HeadTrainConfig, run_frozen_embedding_comparison


def _run(seed_offset=0):
    df = synthetic_corpus(n_prompts=15)
    raw = extract_raw(df.text)
    emb = np.random.default_rng(1).normal(size=(len(df), 24)).astype(np.float32)   # 合成 embedding，只測流程
    g = df.prompt_id.to_numpy()
    fold = make_outer_folds(g)
    seen = []

    def hook(split, fz):
        assert fz.n_fit_samples_ == len(split.train_idx)                  # featurizer 只用外層訓練集
        for a, b in [(split.train_idx, split.val_idx), (split.fit_idx, split.es_idx)]:
            assert not set(g[a]) & set(g[b])
        seen.append(split.fold)

    cfg = HeadTrainConfig(max_epochs=4, patience=2, seeds=(0, 1), batch_size=32)
    rc = run_frozen_embedding_comparison(emb, raw, df.model, g, fold, cfg, log=lambda *_: None, split_hook=hook)
    return rc, seen


def test_runner_schema_and_protocol():
    rc, seen = _run()
    assert seen == [0, 1, 2, 3, 4]
    ft = rc.fold_table()
    assert set(ft.condition) == {"T0_transformer", "T1_transformer_stylo"} and len(ft) == 10
    for c in ["T0_transformer", "T1_transformer_stylo"]:
        assert rc.oof(c).tolist().count(None) == 0
    per_seed = rc.fold_table(seed=0)
    assert len(per_seed) == 10 and (per_seed.best_epoch >= 1).all()
    cmp = rc.compare("T0_transformer", "T1_transformer_stylo", n_boot=50)
    assert cmp["n_folds"] == 5 and cmp["n_oof_docs"] == len(rc.y)


def test_runner_is_deterministic_on_cpu():
    a, _ = _run(); b, _ = _run()
    cols = ["condition", "fold", "balanced_accuracy"]
    assert a.fold_table()[cols].equals(b.fold_table()[cols])
