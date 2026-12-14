# PartD folder guide

This guide describes the purpose of the main folders and the experiment output areas. Historical output paths are kept stable because phase runners and provenance manifests refer to them.

## Project folders

| Folder | Purpose |
|---|---|
| `configs/` | Baseline, Transformer, and LoRA experiment settings. |
| `data/local_preview/` | Three-row unlabeled preview used only to smoke-test inference. It is not the official Kaggle test set. |
| `docs/` | Research notes, experiment plan, checkpoint notes, and this folder guide. |
| `experiments/results/` | Original TF-IDF metrics plus the canonical saved five-fold split indices and assignments. Downstream phases depend on these paths. |
| `experiments/predictions/` | Historical Phase 3 TF-IDF OOF predictions. |
| `experiments/historical_scripts/` | Original one-off baseline script, retained as historical evidence. Use `src.training.train_baseline` for repeatable runs. |
| `notebooks/` | Exploration, result analysis, and both C1/C2 Kaggle submission notebooks. |
| `outputs/phase3/` | Frozen embedding results, five-fold full fine-tuning and LoRA checkpoints, comparison, plots, and report. |
| `outputs/phase4/` | Original frozen DeBERTa all-data classifier, model asset ZIP, and report. |
| `outputs/phase4_candidates/c_search/` | Phase 4.3 Logistic Regression C search and OOF results. |
| `outputs/phase4_candidates/c_search_audit/` | Phase 4.3.1 cross-phase prediction and metric audit. |
| `outputs/phase4_candidates/c1_nested/` | C1 package, report, and nested validation outputs. |
| `outputs/phase4_candidates/deployment_comparison/` | Phase 4.4 C1/C2 comparison, C2 classifier/assets, and runtime audit records. Its Kaggle notebook is in `notebooks/`. |
| `outputs/phase5/phase5_1_tfidf/` | Word and `char_wb` TF-IDF grouped OOF runs. |
| `outputs/phase5/phase5_2_error_analysis/` | OOF alignment, row/class/prompt errors, and confusion matrices. |
| `outputs/phase5/phase5_3_character_ablation/` | Controlled `char`/`char_wb`, feature-combination, normalization, and C ablation. |
| `outputs/phase5/phase5_4_nested_probability_fusion/` | Nested OOF probability fusion evaluation. |
| `outputs/phase5/phase5_4_1_independent_audit/` | Independent Phase 5.4 reconstruction and integrity audit. |
| `outputs/phase5/phase5_5_full_data_deployment/` | Full-data model bundle and inference code. `candidate_submission.parquet` contains only three preview rows and is not uploadable. |
| `outputs/phase5/phase5_6_official_test_inference/` | Preflight report; inference is blocked until the official test file and sample submission are available. |
| `src/data/` | Input validation, text cleaning, and prompt-group split utilities. |
| `src/evaluation/` | Metrics, plots, Phase 3/4 analysis, and candidate packaging. |
| `src/models/` | TF-IDF and classifier construction. |
| `src/phase5/` | Reproducible Phase 5 runners and independent fusion audit. |
| `src/training/` | Baseline, frozen embedding, Transformer, and final-model training entry points. |
| `submissions/` | Optional local submission output; generated CSV files are ignored by Git. |

## Cleanup notes

- The root `test.csv` was a three-row preview, so it is now `data/local_preview/test_preview.csv`. The baseline configuration, runner, exploration notebook, Phase 4.4 scripts, and reports use that explicit path. Kaggle notebooks still read competition input from `/kaggle/input`.
- The root TF-IDF script moved to `experiments/historical_scripts/historical_phase3_tfidf_baseline.py`. Its maintained replacement is `python -m src.training.train_baseline --config configs/baseline.yaml`.
- Four Phase 4.4 local preview Parquet files and the old ignored `submissions/baseline_submission.csv` were removed after their checks completed. Their validation details remain in JSON/manifests; model assets and OOF evidence were preserved.
- Python `__pycache__` folders were removed. They are generated automatically and excluded by `.gitignore`.
