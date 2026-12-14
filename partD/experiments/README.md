# Shared experiment inputs and baseline records

- `results/`: original grouped fold indices, fold assignments, TF-IDF baseline metrics, fold scores, and confusion matrix. Later Phase 3 to Phase 5 scripts refer to these exact paths and hashes.
- `predictions/`: the historical Phase 3 TF-IDF OOF predictions used in later comparisons.
- `historical_scripts/`: original one-off script retained for audit. Use `src.training.train_baseline` for reproducible baseline runs.

These are shared source artifacts, not scratch folders. Keep the row order and split artifacts unchanged when running downstream experiments.
