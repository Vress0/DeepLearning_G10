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
- Kaggle Internet-Off execution and C=1 candidate submission scoring. The original Phase 4 public score is 0.3410.
- Strict nested cross-validated ensemble evaluation.

## Phase 4: final fit and Kaggle first-submission pipeline

### Implemented

- `src/training/train_final_frozen.py` reuses the Phase 3 model/tokenizer, maximum length, attention-mask mean pooling, FP16 CUDA extraction and Logistic Regression settings to fit on all labelled rows.
- The final artifacts include the classifier, explicit alphabetical label mapping, training summary/configuration, 2,699 × 768 extracted embeddings, row-to-source mapping and an extraction log.
- `src/training/package_phase4_assets.py` copies complete model/tokenizer files from the verified Hugging Face cache, checks checksums, and builds the Kaggle ZIP bundle.
- The Kaggle Notebook can discover a standalone `kaggle_model_assets.zip`, check its CRC, and extract it under `/kaggle/working`; this supports Kaggle Dataset upload flows that accept files but not folders.
- `notebooks/kaggle_submission.ipynb` has seven executable code cells for environment/data checks, local-only loading, inference, Parquet writing and validation.

### Actually run

- All 2,699 training rows were embedded with `microsoft/deberta-v3-small` on the RTX 4060 Laptop GPU and the Phase 3-selected classifier was fitted on those rows.
- The Kaggle Notebook cells were executed locally against the three-row preview test file. `submission.parquet` was readable and passed column, row count, label, null and exact ID order checks.
- The notebook smoke test is not a competition score, since local `test.csv` contains only three preview rows.

### Not yet run / deferred

- The C=1 candidate has not yet been run/submitted inside Kaggle. The original Phase 4 public score is 0.3410.
- Original Phase 4 public score: `0.3410`. The separate C=1 candidate has not been submitted and has no Kaggle score yet.
- The original full-data Phase 4 Logistic Regression emitted a convergence warning at `max_iter=2000`; that saved Phase 4 model remains as the baseline submission reference. The separate C=1 candidate uses `max_iter=5000` and converges.
- Fine-tuning and LoRA are not used for the Phase 4 final model because their Phase 3 grouped OOF results were weaker.
- The 18 classes match the Phase 3 saved mapping; a separate official Kaggle label schema has not been independently compared and should be checked before upload.

## Phase 4.1 diagnostic (completed; one-off outputs cleaned)

- The original five saved prompt-grouped folds and 2,699 row IDs/labels were revalidated. Rebuilt `max_iter=2000` OOF predictions exactly match the saved Phase 3 predictions (zero mismatched rows); re-extracted embeddings exactly match the saved Phase 4 embeddings.
- All-data convergence: 2,000 stops at the iteration cap with a warning; 5,000 and 10,000 both converge at 2,719 iterations. These full-training scores are resubstitution scores only.
- Same-fold validation: 2,000 averages Balanced Accuracy 0.3715 / Macro F1 0.3686 with warnings in 2/5 folds; 5,000 and 10,000 average 0.3708 / 0.3677 with no warnings, and 38 OOF rows change from 2,000 to 5,000. The converged setting did not improve grouped validation scores. The original classifier remains unchanged as the baseline submission reference; convergence alone is not evidence for the 0.3410 Kaggle public score.
- Kaggle logs reported scikit-learn 1.6.1 loading a classifier serialized under 1.9.1 and an anomalous Mistral regex warning alongside DeBERTa. The isolated 1.6.1 test found `predict_proba` incompatibility, while `predict` agreed on saved embeddings. No Kaggle labels were used.

## Phase 4.2 runtime audit (completed locally; one-off outputs cleaned)

- The classifier pickle was tested with scikit-learn 1.9.1 and isolated 1.6.1 against identical saved Phase 4 training embeddings. The 1.6.1 load warns and its `predict_proba` API fails, while `predict` agrees on every saved row. The original submission uses `predict`; no public-score cause is established.
- Actual Kaggle runtime parity was not tested; the audit did not explain the public score. One-off diagnostic scripts, notebook and local audit outputs were removed during cleanup; the findings are summarized here and in README.

## Phase 4 score candidate: fixed C=1

- Added `src/evaluation/phase4_nested_search.py`. Run it with `conda run -n name-that-llm-gpu python -m src.evaluation.phase4_nested_search`; outputs go to `outputs/phase4_candidates/c1_nested/validation/`. It uses the saved five outer prompt-group folds and four inner grouped folds per outer training set to choose among Logistic Regression C values 1, 2, and 4, and also evaluates fixed C=1 and C=4 on each exact same outer fold.
- Nested selected C was `[2, 2, 1, 1, 1]`; selected-C outer OOF Balanced Accuracy/Macro F1 were `0.3767 / 0.3716`. Fixed C=1 was `0.3760 / 0.3697`; fixed C=4 was `0.3726 / 0.3701`. All fixed C=1 and C=4 outer fits converged.
- The fixed C=1 candidate improves outer grouped Balanced Accuracy by `0.0033` against C=4 but lowers Macro F1 by `0.0004`. This small metric tradeoff is evidence for a candidate, not proof of Kaggle improvement.
- Added `src/evaluation/package_phase4_c1_candidate.py`, `notebooks/kaggle_submission_candidate_c1.ipynb`, and an independent asset ZIP/report under `outputs/phase4_candidates/c1_nested/`; nested fold evidence is in its `validation/` subfolder. Recreate the package with `conda run -n name-that-llm-gpu python -m src.evaluation.package_phase4_c1_candidate`. The all-data candidate classifier converged at 776 iterations. Original Phase 3/Phase 4 model, ZIP, and submission Notebook remain intact.
- The candidate notebook was executed locally against the three-row preview file and produced a valid `submission.parquet`. This checks notebook and schema behavior only. The Kaggle public score remains unknown until that notebook is run and submitted on Kaggle.
