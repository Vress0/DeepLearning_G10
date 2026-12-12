# Name That LLM — reproducible research project

This directory contains a leakage-safe baseline and optional Transformer/LoRA experiments for the Kaggle **Name That LLM** competition. The split keeps every `prompt_id` in one fold, which prevents near-duplicate prompts from crossing train and validation.

## Quick start

```bash
cd partD
python -m pip install -r requirements.txt
python -m src.training.train_baseline --config configs/baseline.yaml
```

## NVIDIA GPU environment

The tested local setup uses a separate Conda environment so it does not alter the existing CPU environment:

```powershell
conda create -n name-that-llm-gpu python=3.12 -y
conda run -n name-that-llm-gpu python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
conda run -n name-that-llm-gpu python -m pip install -r requirements-gpu.txt
conda run -n name-that-llm-gpu python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Verified on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), NVIDIA driver 592.00: Python 3.12.14, PyTorch 2.11.0+cu128, CUDA runtime 12.8, Transformers 5.27.0, PEFT 0.22.0 and Accelerate 1.16.0. The PyTorch CUDA wheel was installed separately to avoid replacing it with a CPU build. The DeBERTa tokenizer also needs SentencePiece and protobuf; both are included in `requirements-gpu.txt`.

Activate the environment for commands by prefixing them with `conda run -n name-that-llm-gpu`, for example:

```powershell
conda run -n name-that-llm-gpu python -m src.training.extract_embeddings --config configs/transformer.yaml
```

The baseline trains word and character TF-IDF features with balanced Logistic Regression. It writes:

- `experiments/results/baseline_metrics.json`
- `experiments/results/baseline_fold_scores.csv`
- `experiments/results/baseline_confusion_matrix.png`
- `experiments/predictions/baseline_oof_predictions.csv`
- `submissions/baseline_submission.csv` (when `test.csv` is available)

Paths in YAML are resolved relative to `partD`, and all random seeds are explicit. For Transformer experiments install the commented optional dependencies in `requirements.txt`, then use `configs/transformer.yaml` or `configs/lora.yaml` with `src.training.train_transformer`.

## Project layout

`src/data` validates and cleans CSVs; `src/models` contains TF-IDF, Transformer and LoRA building blocks; `src/training` contains repeatable entry points; `src/evaluation` saves metrics and plots; `configs` stores experiment settings; `notebooks` is reserved for exploratory and result-analysis notebooks. Small hardware/optimizer smoke checks are kept separately in `experiments/diagnostics/` and are not part of the normal training workflow.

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

## Phase 3 GPU experiments (December 2026)

The experiments below use `name-that-llm-gpu`, `microsoft/deberta-v3-small`, and the saved five-fold `StratifiedGroupKFold` assignments grouped by `prompt_id`. The measured device was an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), with PyTorch `2.11.0+cu128` and CUDA runtime `12.8`.

| Experiment | Status | OOF Accuracy | Balanced Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Completed baseline | 0.3138 | 0.3137 | 0.3057 |
| Frozen DeBERTa + Logistic Regression | Completed, five folds | 0.3716 | 0.3715 | 0.3689 |
| DeBERTa full fine-tuning | Completed, five folds, 3 epochs | 0.2227 | 0.2226 | 0.1927 |
| Initial LoRA diagnostic (low head LR) | Completed, diagnostic only | 0.0571 | 0.0571 | 0.0285 |
| LoRA, tuned learning rates | Completed, earlier run | 0.1386 | 0.1386 | 0.1050 |
| LoRA final repeat | Completed, five folds | 0.1386 | 0.1386 | 0.1050 |

Results, fold checkpoints/adapters, OOF predictions, plots and logs are stored in `outputs/phase3/`. Regenerate the comparison and report with:

```powershell
conda run -n name-that-llm-gpu python -m src.evaluation.phase3_analysis
```

The report is `outputs/phase3/PHASE3_REPORT.md`. Frozen embeddings were the best individual method. Equal soft voting scored 0.3861 accuracy / 0.3860 balanced accuracy / 0.3811 Macro F1; weighted voting scored 0.3876 / 0.3875 / 0.3811. Weighted voting and stacking are exploratory because the base OOF predictions were not produced by nested cross-fitting. Full Transformer fine-tuning and LoRA underperformed the frozen embedding classifier in these configurations. No Kaggle test labels were used. Hyperparameter sweeps and final all-data retraining remain deferred.

## Data

Expected training columns are `id`, `prompt_id`, `text`, and `model`; test data needs `id` and `text`. Keep raw Kaggle files outside version control or place copies in `data/raw` and update the YAML paths.
