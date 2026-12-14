# Name That LLM — reproducible research project

This directory contains a leakage-safe baseline and optional Transformer/LoRA experiments for the Kaggle **Name That LLM** competition. The split keeps every `prompt_id` in one fold, which prevents near-duplicate prompts from crossing train and validation.

## Quick start

```bash
cd partD
python -m pip install -r requirements.txt
python -m src.training.train_baseline --config configs/baseline.yaml
```

The configured local test file is a three-row smoke-test preview. The baseline runner skips submission generation for this preview. Set `data.test_path` to a separately obtained full test set only when intentionally creating a local prediction file; Kaggle submissions are produced by the dedicated competition notebooks.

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
- `submissions/baseline_submission.csv` (when a test file is configured)

Paths in YAML are resolved relative to `partD`, and all random seeds are explicit. For Transformer experiments install the commented optional dependencies in `requirements.txt`, then use `configs/transformer.yaml` or `configs/lora.yaml` with `src.training.train_transformer`.

## Project layout

`src/data` validates and cleans CSVs; `src/models` contains TF-IDF, Transformer and LoRA building blocks; `src/training` contains repeatable entry points; `src/evaluation` saves metrics and plots; `configs` stores experiment settings; `notebooks` contains exploratory, result-analysis, and Kaggle submission notebooks.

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

The report is `outputs/phase3/PHASE3_REPORT.md`. Frozen embeddings were the best individual method. Equal soft voting scored 0.3861 accuracy / 0.3860 balanced accuracy / 0.3811 Macro F1; weighted voting scored 0.3876 / 0.3875 / 0.3811. Weighted voting and stacking are exploratory because the base OOF predictions were not produced by nested cross-fitting. Full Transformer fine-tuning and LoRA underperformed the frozen embedding classifier in these configurations. No Kaggle test labels were used. Broader Transformer and strictly nested ensemble experiments remain deferred; a C=1 classifier candidate and Kaggle submission Notebook are available below.

## Phase 4 final model and first submission

Phase 3 selected frozen `microsoft/deberta-v3-small` embeddings with balanced Logistic Regression. Phase 4 fits that configuration on all 2,699 labelled rows; this final fit is for inference and has no independent validation score. It writes the classifier, saved label ordering, fit configuration/summary, extracted training embeddings and row mapping under `outputs/phase4/final_model/`.

```powershell
conda run -n name-that-llm-gpu python -m src.training.train_final_frozen --config configs/transformer.yaml
conda run -n name-that-llm-gpu python -m src.training.package_phase4_assets
```

`outputs/phase4/kaggle_model_assets.zip` is the original standalone offline bundle. The redundant extracted copy has been removed. Upload the ZIP to a Kaggle Dataset and attach it with competition data; the notebook discovers and safely extracts it under `/kaggle/working`. Run `notebooks/kaggle_submission.ipynb` with Internet Off. The notebook uses local-only Hugging Face loading and writes `/kaggle/working/submission.parquet`. It falls back to CPU if CUDA is unavailable.

The notebook was executed locally end to end against `data/local_preview/test_preview.csv`, a three-row preview. Its temporary Parquet output passed schema, ID order, row count, label and read-back checks, and was removed after validation. This verifies the inference pipeline only; it does not measure hidden-test or competition performance. The preview is not the official test set. See `outputs/phase4/PHASE4_REPORT.md` for environment, artifacts and limitations. `pyarrow` is included in `requirements.txt` for Parquet output.

## Phase 4.1 / 4.2 diagnostics (completed)

The diagnostics confirmed that `max_iter=5000` converges in all folds but did not improve grouped validation over the original setting. The scikit-learn 1.6.1 pickle test showed a `predict_proba` compatibility error; the competition notebook uses `predict`, which matched on saved training embeddings. Local CPU/GPU fixture token IDs and predicted classes matched. Actual Kaggle runtime parity was not verified, so these checks do not explain the public score `0.3410`.

The one-off diagnostic notebooks, scripts, local arrays and extracted duplicate model bundles have been removed from the working project because they do not create a competition submission or change the selected candidate. The concise findings remain in this README and the phase notes. The original Phase 4 classifier and submission notebook remain available.

## Phase 4 score candidate: frozen DeBERTa, C=1

The one-off Kaggle runtime diagnostic did not produce a competition score; its files have been removed. A separate C=1 classifier package and Kaggle submission notebook provide a directly submit-able candidate without replacing the original Phase 4 artifacts.

- Nested prompt-grouped validation used the saved five outer folds. Inner folds selected C values `[2, 2, 1, 1, 1]`; the nested selection procedure scored Balanced Accuracy `0.3767` and Macro F1 `0.3716`. Fixed C=4 on those same outer folds scored `0.3726` / `0.3701`.
- A fixed C=1 classifier on those identical outer folds scored Balanced Accuracy `0.3760` and Macro F1 `0.3697`. Against fixed C=4, Balanced Accuracy improved by `0.0033`, while Macro F1 was lower by `0.0004`. All five C=1 outer fits converged.
- These local grouped validation results are separate from the leaderboard. The C=1 candidate subsequently received Kaggle public score `0.345`, versus `0.341` for the original C=4 submission.
- Candidate files: `notebooks/kaggle_submission_candidate_c1.ipynb`, `src/evaluation/phase4_nested_search.py`, `src/evaluation/package_phase4_c1_candidate.py`, and `outputs/phase4_candidates/c1_nested/` (ZIP, report and nested validation files).

The C=1 candidate achieved Kaggle public score `0.345`, an increase of `0.004` (0.4 percentage points) over the original `0.341`. The local three-row Parquet check only verified the submission format; the score came from the Kaggle submission.

## Phase 5 sparse TF-IDF ablations

- **Phase 5.1:** grouped OOF word, `char_wb`, and word + `char_wb` TF-IDF baselines at C=1/2. Best new pooled OOF BA was `0.2974`; best Macro F1 was `0.2872`. The historical Phase 3 word + `char` baseline remains stronger at BA `0.3137` / Macro F1 `0.3057`. Its reproduction differs from the original OOF on 3/2,699 labels and is not exact.
- **Phase 5.2:** aligned historical and reproduced TF-IDF, sparse candidates, and Frozen DeBERTa C=2 OOF outputs; saved row/class/prompt error analyses and confusion matrices. At that phase, compatible probabilities for the exact candidates were unavailable, so hard-label complementarity was not treated as proof of fusion benefit. Phase 5.4 later generated nested probabilities for the selected DeBERTa C=2 and word + `char` TF-IDF C=4 pair.
- **Phase 5.3:** controlled `char` versus `char_wb`, character-only versus word+character, and FeatureUnion-style versus explicit post-concatenation row L2 ablation; C was pre-registered as 1/2/4. It completed 90 grouped fold fits with no convergence warnings. Matched-fold results generally favored `char` over `char_wb`; extra row-wise normalization reduced BA in all six matched comparisons. Word features usually helped over character-only. The closest historical match (word + `char`, FeatureUnion-style, C=4) scored BA `0.3137` / Macro F1 `0.3058` and exactly matches the Phase 5.1 reproduction's hard predictions. That reproduction still differs from the original Phase 3 OOF on 3/2,699 rows (all in fold 3); historical runtime metadata is incomplete. Phase 5.3 uses max_iter=5000 versus historical 3000; Phase 5.1 used a 100,000-feature word vocabulary versus Phase 5.3's 150,000, so Phase 5.1 `char_wb` results are not exact matches to this ablation.
- **Phase 5.4.1:** independently reconstructed the nested fusion audit and checked source artifacts without retraining.
- **Phase 5.5:** fitted full-data DeBERTa C=2 and word + raw-char TF-IDF C=4 models, selected fusion weights 0.2/0.8, and packaged an inference bundle. Its three-row preview Parquet is a format check only, not a competition submission.
- **Phase 5.6:** official inference is blocked because the complete competition test file and official sample submission are absent. No full-test predictions or Kaggle submission were produced. See `outputs/phase5/phase5_6_official_test_inference/PHASE5_6_REPORT.md`.
- **Recommendation:** nested fusion OOF results are promising, but deployment output still requires the official test set and sample submission. Do not treat OOF metrics or local preview output as a Kaggle score.

Reports and reproducible runners: `outputs/phase5/phase5_1_tfidf/`, `outputs/phase5/phase5_2_error_analysis/`, `outputs/phase5/phase5_3_character_ablation/`, `outputs/phase5/phase5_4_nested_probability_fusion/`, and `src/phase5/`.

## Folder map

```text
configs/                         Experiment settings
data/local_preview/              Three-row local inference preview; not official Kaggle test data
docs/                            Experiment plan, checkpoint notes, and research notes
experiments/historical_scripts/  Preserved original one-off baseline script
experiments/predictions/         Original baseline OOF predictions
experiments/results/             Original grouped folds and baseline metrics
notebooks/                       Exploration, result analysis, and C1/C2 Kaggle inference notebooks
outputs/phase3/                  Transformer cross-validation runs, logs, plots, and fold checkpoints
outputs/phase4/                  Frozen DeBERTa final model and original Kaggle bundle
outputs/phase4_candidates/       C searches, audits, and deployment candidates
outputs/phase5/                  Sparse ablations, error analysis, fusion, and deployment artifacts
src/data/                        Input validation, cleaning, and group splits
src/evaluation/                  Metrics and experiment analysis/package entry points
src/models/                      TF-IDF and model-building components
src/phase5/                      Phase 5 reproducible experiment runners
src/training/                    Baseline, embedding, Transformer, and deployment training entry points
submissions/                     Generated local submission files (ignored by Git)
```

`train.csv` remains the labelled training source. The former root `test.csv` was moved to `data/local_preview/test_preview.csv` because it contains only three rows; Kaggle notebooks still read the official competition test file from `/kaggle/input`.

The original exploratory baseline script is retained as `experiments/historical_scripts/historical_phase3_tfidf_baseline.py`. Use `src.training.train_baseline` for current repeatable runs.

Saved Phase 3 to Phase 5 output folders contain source-linked results and are intentionally kept in their existing names. See `docs/folder_guide.md` for a directory-by-directory guide. C1 and C2 Kaggle notebooks are together in `notebooks/`.

## Data

Expected training columns are `id`, `prompt_id`, `text`, and `model`; test data needs `id` and `text`. Keep raw Kaggle files outside version control or place copies in `data/raw` and update the YAML paths.
