# Checkpoint 2 and Phase 3 experiment notes

## Dataset and validation

- Training set: 2,699 examples, 150 `prompt_id` groups, 18 model classes.
- Validation: saved five-fold `StratifiedGroupKFold` assignments; all comparisons are aligned to these folds.
- TF-IDF baseline: Accuracy 0.3138, balanced accuracy 0.3137, Macro F1 0.3057.
- Frozen DeBERTa embedding and full fine-tuning use `microsoft/deberta-v3-small`, maximum length 384 (observed maximum 351).

## Environment and runs

- Conda environment: `name-that-llm-gpu`; Python 3.12.14.
- RTX 4060 Laptop GPU, 8 GB VRAM; PyTorch 2.11.0+cu128, CUDA runtime 12.8.
- Frozen embedding + balanced Logistic Regression: Accuracy 0.3716, balanced accuracy 0.3715, Macro F1 0.3689.
- Full fine-tuning, 3 epochs, batch size 4, accumulation 2, FP16 and gradient checkpointing: Accuracy 0.2227, balanced accuracy 0.2226, Macro F1 0.1927. Completed all five folds without OOM; observed peak allocation about 2.7 GiB.
- Initial LoRA run (head learning rate too low): Accuracy 0.0571, balanced accuracy 0.0571, Macro F1 0.0285; retained as a diagnostic.
- Tuned LoRA run (adapter LR 1e-4, head LR 1e-3): Accuracy 0.1386, balanced accuracy 0.1386, Macro F1 0.1050.
- Final LoRA repeat with the tuned configuration: completed all five folds. OOF Accuracy 0.1386, balanced accuracy 0.1386, Macro F1 0.1050. Peak CUDA allocation across folds was about 1.43 GiB.

## Current interpretation

Frozen embeddings currently lead the tested methods and improve over the TF-IDF baseline. Fine-tuning and LoRA settings tested so far underperform the baseline. These are grouped validation results on a small dataset, not Kaggle test scores.

Soft-voting results can be computed from the available base OOF probability files. Weighted voting and stacking on those files are exploratory because each base model's OOF rows are not jointly nested out of fold for fitting a meta-model or selecting weights. A strictly unbiased ensemble result would need nested cross-fitting.

## Artifact locations

- Per-method metrics, predictions, fold checkpoints/adapters, epoch histories and plots: `outputs/phase3/{frozen_embedding,full_finetuning,lora,lora_lr_tuned,lora_final}/`.
- Same-fold comparison and ensemble artifacts: `outputs/phase3/comparison/final/`.
- Final report: `outputs/phase3/PHASE3_REPORT.md`.

## Deferred work

- Hyperparameter sweeps and strict nested ensemble evaluation.
- Retrain selected model on all labelled rows and evaluate a Kaggle submission.
