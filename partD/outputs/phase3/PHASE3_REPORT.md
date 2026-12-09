# Phase 3 — Transformer GPU experiment report

## Environment

- Conda: `name-that-llm-gpu`; Python 3.12.14.
- NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB; PyTorch 2.11.0+cu128, CUDA runtime 12.8.
- Model/tokenizer: `microsoft/deberta-v3-small`; local cached weights used during training.
- Dataset: 2,699 rows, 150 prompt groups, 18 classes; all comparisons use the saved five-fold `StratifiedGroupKFold` assignments.
- Maximum observed tokenizer length: 351; runs used max_length 384. Full fine-tuning used batch 4, accumulation 2, FP16 autocast, gradient checkpointing. LoRA used batch 4, accumulation 2, FP16.

## OOF model comparison

Pooled out-of-fold predictions are aligned to the same saved five-fold group split.

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.3138 | 0.3137 | 0.3057 |
| Frozen DeBERTa + Logistic Regression | 0.3716 | 0.3715 | 0.3689 |
| DeBERTa Full Fine-tuning | 0.2227 | 0.2226 | 0.1927 |
| DeBERTa LoRA (final) | 0.1386 | 0.1386 | 0.1050 |
| LoRA initial LR diagnostic | 0.0571 | 0.0571 | 0.0285 |
| soft_vote_equal | 0.3861 | 0.3860 | 0.3811 |
| weighted_vote_group_cv | 0.3876 | 0.3875 | 0.3811 |
| stacking_group_oof | 0.3816 | 0.3815 | 0.3742 |

## Fold spread and compute

Fold scores are in `comparison/final/fold_comparison_all.csv`; Transformer per-fold loss curves, checkpoints, timing and peak CUDA allocation are under each model's `fold_*/` directory. `training_compute_summary.csv` consolidates runtime and peak memory. Frozen embedding fold scores and extraction timing are under `frozen_embedding/results/` and `frozen_embedding/logs/`.

## Fold variation

| Model | Accuracy mean ± SD | Balanced accuracy mean ± SD | Macro F1 mean ± SD |
|---|---:|---:|---:|
| DeBERTa Full Fine-tuning | 0.2227 ± 0.0077 | 0.2227 ± 0.0077 | 0.1735 ± 0.0148 |
| DeBERTa LoRA (final) | 0.1386 ± 0.0161 | 0.1385 ± 0.0160 | 0.0826 ± 0.0101 |
| Frozen DeBERTa + Logistic Regression | 0.3716 ± 0.0142 | 0.3715 ± 0.0140 | 0.3686 ± 0.0145 |
| LoRA initial LR diagnostic | 0.0571 ± 0.0044 | 0.0574 ± 0.0041 | 0.0073 ± 0.0034 |
| TF-IDF + Logistic Regression | 0.3138 ± 0.0191 | 0.3137 ± 0.0192 | 0.3034 ± 0.0210 |
| soft_vote_equal | 0.3861 ± 0.0069 | 0.3860 ± 0.0067 | 0.3807 ± 0.0092 |
| stacking_group_oof | 0.3816 ± 0.0120 | 0.3815 ± 0.0117 | 0.3725 ± 0.0117 |
| weighted_vote_group_cv | 0.3876 ± 0.0091 | 0.3875 ± 0.0089 | 0.3810 ± 0.0101 |

## Runtime, memory and trainable parameters

| Method | Measured runtime | Peak CUDA allocation | Trainable parameters |
|---|---:|---:|---:|
| Frozen DeBERTa embedding extraction | 62.9s total for extraction + evaluation | unavailable | unavailable |
| Full fine-tuning | 251.9s/fold; 1259.5s total | 2739.2 MiB max | 141,908,754 |
| LoRA final | 137.9s/fold; 689.5s total | 1432.4 MiB max | 235,026 |

Fine-tuning runtime excludes the frozen model loading and final report generation. Frozen embedding extraction was timed as one complete five-fold run. Full fine-tuning updated about 141.9M parameters; LoRA trained 235,026 saved adapter/head parameters. Baseline and frozen Logistic Regression parameter counts were not separately persisted.


## Error analysis

### Frozen DeBERTa + Logistic Regression
Most frequent confusions (true → predicted): gemini-3.8-flash → gemini-3.7-flash (47); gemini-3.7-flash → gemini-3.8-flash (36); gpt-5.6-sol → gpt-5.6-terra (32); gemini-3.6-flash → gemini-3.1-pro-preview (31); glm-5.3-flash → glm-5.3 (30).
Highest class F1: gemini-3.1-pro-preview (0.631); claude-opus-5 (0.580); gpt-6-astra (0.519).
Lowest class F1: claude-fable-5 (0.152); gpt-5.6-sol (0.207); glm-5.3 (0.222).

### DeBERTa LoRA (final)
Most frequent confusions (true → predicted): gemini-3.7-flash → gemini-3.1-pro-preview (71); gemini-3.8-flash → gemini-3.1-pro-preview (67); gemini-3.6-flash → gemini-3.1-pro-preview (66); gpt-5.5 → kimi-k3 (57); claude-opus-4-8 → claude-opus-4-6 (56).
Highest class F1: gemini-3.7-flash (0.272); gemini-3.1-pro-preview (0.266); kimi-k3 (0.236).
Lowest class F1: gpt-5.6-luna (0.000); glm-5.3 (0.000); gpt-5.6-sol (0.012).


## Interpretation and status

- Frozen DeBERTa embeddings + Logistic Regression are the best standalone model on these grouped folds. They improve over TF-IDF on balanced accuracy and macro F1.
- Equal soft voting has the highest Macro F1 among the reported ensembles (0.3811); the weighted vote has the highest raw accuracy and balanced accuracy (0.3876 and 0.3875). Treat weighted/stacked ensemble scores as exploratory because nested cross-fitting was not used.
- Full fine-tuning completed five folds without OOM, but scored below the TF-IDF baseline in this 3-epoch configuration.
- The first LoRA run (`outputs/phase3/lora`) used adapter/head LR 2e-5 and produced near-random predictions; it is retained as a diagnostic only.
- The final LoRA run uses adapter LR 1e-4 and classifier head LR 1e-3. It is the primary LoRA result; earlier tuned and initial diagnostic runs are retained separately.
- Equal soft voting uses only per-row OOF probabilities. The weighted vote and stacking summaries are exploratory: their meta fitting uses OOF features whose base models may have trained on another outer fold, so nested cross-fitting would be needed for a strict leakage-free ensemble estimate.
- No test-label or validation-label fitting is used for base models. Model selection comparisons are exploratory on the same cross-validation set and should be confirmed with a later holdout or Kaggle score.

- Fine-tuning curves are fold-specific; mean curves align on epoch number and report mean ± one standard deviation. `training_seconds_mean.png` compares mean fine-tuning time per fold, while `total_five_fold_runtime.png` compares complete-run totals, including frozen feature extraction. Frozen extraction time is the measured complete five-fold extraction total. CUDA memory is shown only where measured; unavailable values are not estimated.
- During LoRA adapter saving, PEFT emitted non-fatal warnings that a remote base config could not be queried (`WinError 10013`). The configured local cached model was used, all five folds completed, and the adapters and OOF files were saved.

## Files

- `comparison/final/phase3_model_comparison_all.csv`, `fold_comparison_all.csv`, `fold_metric_mean_std.csv`, model/fold confusion matrices, per-class metric charts, class reports, cost summaries and metric plots.
- `frozen_embedding/`, `full_finetuning/`, `lora/`, `lora_lr_tuned/`, and `lora_final/` contain metrics, predictions, configurations, checkpoints/adapters, logs and curves.
