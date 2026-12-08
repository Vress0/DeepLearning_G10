# Name That LLM — reproducible research project

This directory contains a leakage-safe baseline and optional Transformer/LoRA experiments for the Kaggle **Name That LLM** competition. The split keeps every `prompt_id` in one fold, which prevents near-duplicate prompts from crossing train and validation.

## Quick start

```bash
cd partD
python -m pip install -r requirements.txt
python -m src.training.train_baseline --config configs/baseline.yaml
```

The baseline trains word and character TF-IDF features with balanced Logistic Regression. It writes:

- `experiments/results/baseline_metrics.json`
- `experiments/results/baseline_fold_scores.csv`
- `experiments/results/baseline_confusion_matrix.png`
- `experiments/predictions/baseline_oof_predictions.csv`
- `submissions/baseline_submission.csv` (when `test.csv` is available)

Paths in YAML are resolved relative to `partD`, and all random seeds are explicit. For Transformer experiments install the commented optional dependencies in `requirements.txt`, then use `configs/transformer.yaml` or `configs/lora.yaml` with `src.training.train_transformer`.

## Project layout

`src/data` validates and cleans CSVs; `src/models` contains TF-IDF, Transformer and LoRA building blocks; `src/training` contains repeatable entry points; `src/evaluation` saves metrics and plots; `configs` stores experiment settings; `notebooks` is reserved for exploratory and result-analysis notebooks.

Second-stage entry points are also available:

```bash
# Frozen embeddings + Logistic Regression (requires torch and transformers)
python -m src.training.extract_embeddings --config configs/transformer.yaml

# Full fine-tuning or LoRA (requires torch, transformers and peft for LoRA)
python -m src.training.train_transformer --config configs/transformer.yaml
python -m src.training.train_transformer --config configs/lora.yaml --lora

# Compare saved OOF predictions
python -m src.ensemble --predictions experiments/predictions/baseline_oof_predictions.csv
```

The four notebooks mirror these modules. Transformer training records `config.json`, `metrics.json`, `epoch_metrics.csv`, `loss_curve.png`, and the best checkpoint under the configured output directory. CPU-only machines can still run data exploration, the grouped baseline, and result analysis.

## Data

Expected training columns are `id`, `prompt_id`, `text`, and `model`; test data needs `id` and `text`. Keep raw Kaggle files outside version control or place copies in `data/raw` and update the YAML paths.
