# Experiment plan and Phase 3 status

## Completed implementation

- Leakage-safe five-fold `StratifiedGroupKFold` split with `prompt_id` groups and saved fold assignments.
- TF-IDF baseline, frozen Transformer embedding, full fine-tuning, LoRA training, OOF evaluation, and ensemble analysis entry points.
- CUDA training environment isolated in the `name-that-llm-gpu` Conda environment.
- Per-fold Transformer checkpoints/adapters, epoch histories, metrics and OOF predictions are persisted under `outputs/phase3/`.

## Experiments actually run

All methods use the saved five-fold split and `microsoft/deberta-v3-small` where applicable.

| Method | State | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Completed | 0.3138 | 0.3137 | 0.3057 |
| Frozen DeBERTa + Logistic Regression | Completed, five folds | 0.3716 | 0.3715 | 0.3689 |
| Full fine-tuning | Completed, five folds, 3 epochs | 0.2227 | 0.2226 | 0.1927 |
| Initial LoRA diagnostic | Completed; head learning rate was too low | 0.0571 | 0.0571 | 0.0285 |
| Tuned LoRA run | Completed; adapter LR 1e-4, head LR 1e-3 | 0.1386 | 0.1386 | 0.1050 |
| Final LoRA repeat | Completed, five folds | 0.1386 | 0.1386 | 0.1050 |

Hardware: RTX 4060 Laptop GPU with 8 GB VRAM, Python 3.12.14, PyTorch 2.11.0+cu128, CUDA runtime 12.8. Maximum observed token length was 351; model runs used max length 384.

## Analysis and next steps

1. The five `lora_final/fold_*` outputs, 2,699-row OOF predictions, fold scores and metrics are present and aligned to the saved split.
2. Comparison tables, class/fold charts and `outputs/phase3/PHASE3_REPORT.md` have been regenerated from the completed runs.
3. Review class-level error plots and the exploratory ensemble limitations before presenting results.

The strongest standalone method is frozen DeBERTa + Logistic Regression (Macro F1 0.3689). Equal soft voting reached Macro F1 0.3811. Weighted voting reached Accuracy 0.3876 / balanced accuracy 0.3875, but its estimate remains exploratory without nested cross-fitting.

No GPU training jobs remain active. Do not duplicate completed runs without a new experiment design. Ensemble weighted voting and stacking derived from these base OOF files are exploratory; strict unbiased evaluation would require nested cross-fitting of base models and meta selection.

## Deferred experiments

- Hyperparameter sweeps (batch sizes and epoch counts).
- Final all-data model retraining and Kaggle submission scoring.
- Strict nested cross-validated ensemble evaluation.
