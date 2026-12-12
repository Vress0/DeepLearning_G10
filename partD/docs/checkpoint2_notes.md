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
- Packaged full offline model/tokenizer files and classifier in `outputs/phase4/kaggle_model_assets.zip`; file checksums and the asset list are in `outputs/phase4/ASSET_MANIFEST.md`. The redundant extracted directory was removed after hash comparison.
- Created `notebooks/kaggle_submission.ipynb`, with local-only model loading and CPU fallback.
- Locally executed the notebook against the three-row preview `test.csv`; the Parquet file was read back and validated. This smoke test does not indicate hidden-test performance.
- Kaggle Internet-Off execution and official submission remain pending.
- Environment: Python 3.12.14, PyTorch 2.11.0+cu128 / CUDA 12.8, Transformers 5.27.0, scikit-learn 1.9.1, pyarrow 26.0.1, RTX 4060 Laptop GPU (8 GB).
- The final all-data classifier reached the configured `max_iter=2000` and emitted scikit-learn's convergence warning. No validation metric is attached to the all-data fit; the Phase 3 OOF metrics remain the only grouped validation estimate.

## Phase 4.1 / 4.2 diagnostics (completed locally; temporary outputs cleaned)

- Saved OOF predictions and re-extracted embeddings matched their Phase 4 references exactly.
- Increasing `max_iter` to 5,000 removed fold convergence warnings but slightly lowered grouped validation metrics; this does not explain the Kaggle public score.
- The scikit-learn 1.6.1 test found a `predict_proba` compatibility error, while `predict` matched 1.9.1 on saved embeddings. Local CPU/GPU fixture token IDs and predicted classes matched.
- Actual Kaggle runtime parity remains unverified. Diagnostic scripts, notebook and bulky temporary outputs were removed after recording these conclusions.
## Phase 4 score-improvement candidate

- A score diagnostic notebook alone cannot reveal a Kaggle competition score; that requires producing and submitting `submission.parquet` in a competition notebook.
- Nested prompt-grouped validation was run for C selection from `{1, 2, 4}`. Selected C values across the five original outer folds: `[2, 2, 1, 1, 1]`. Nested procedure: Balanced Accuracy `0.3767`, Macro F1 `0.3716`.
- Fixed C=1 versus fixed C=4 on identical outer folds: Balanced Accuracy `0.3760` vs `0.3726` (+`0.0033`); Macro F1 `0.3697` vs `0.3701` (-`0.0004`). All fits converged. No test rows or hidden labels were used to tune.
- An independent all-data C=1 classifier ZIP and candidate notebook were created under `outputs/phase4_candidates/c1_nested/` and `notebooks/kaggle_submission_candidate_c1.ipynb`. Nested validation CSVs are under `outputs/phase4_candidates/c1_nested/validation/`. Local three-row preview inference wrote and read back valid Parquet. This is not a Kaggle score.
- To measure competition performance, upload `outputs/phase4_candidates/c1_nested/name_that_llm_frozen_c1_assets.zip` to a Kaggle Dataset, attach it to the competition Notebook along with competition inputs, run `notebooks/kaggle_submission_candidate_c1.ipynb`, and submit `/kaggle/working/submission.parquet` as a new submission. Retain the existing Phase 4 submission as the comparison reference.
