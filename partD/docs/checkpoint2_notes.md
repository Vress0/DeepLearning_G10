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
- Kaggle Internet-Off execution and official submission scoring; final all-data model fit is complete.

## Phase 4 status (final model and Kaggle first-submission preparation)

- Implemented and executed a final fit of the Phase 3-selected frozen DeBERTa + balanced Logistic Regression model on all 2,699 labelled rows. Outputs are in `outputs/phase4/final_model/`.
- Packaged full offline model/tokenizer files and classifier into `outputs/phase4/kaggle_model_assets/` and `outputs/phase4/kaggle_model_assets.zip`; file checksums and the asset list are in `ASSET_MANIFEST.md`.
- Created `notebooks/kaggle_submission.ipynb`, with local-only model loading and CPU fallback.
- Locally executed the notebook against the three-row preview `test.csv`; the Parquet file was read back and validated. This smoke test does not indicate hidden-test performance.
- Kaggle Internet-Off execution and official submission remain pending.
- Environment: Python 3.12.14, PyTorch 2.11.0+cu128 / CUDA 12.8, Transformers 5.27.0, scikit-learn 1.9.1, pyarrow 26.0.1, RTX 4060 Laptop GPU (8 GB).
- The final all-data classifier reached the configured `max_iter=2000` and emitted scikit-learn's convergence warning. No validation metric is attached to the all-data fit; the Phase 3 OOF metrics remain the only grouped validation estimate.
