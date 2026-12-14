# Phase 4 C=1 submission candidate

## Why this candidate exists

This is a separate candidate bundle and Kaggle submission notebook. The original Phase 4 classifier, ZIP, and notebook remain unchanged.
The DeBERTa backbone, tokenizer, max length, pooling, embedding precision policy, labels, and preprocessing are unchanged. Only the Logistic Regression C and iteration limit differ.

## Grouped validation evidence

A nested prompt-grouped CV used the original five outer splits. Within each outer training partition, C was selected from 1, 2, and 4 by four-fold StratifiedGroupKFold. The selected values were `2.0, 2.0, 1.0, 1.0, 1.0`; C=1 was selected in 3/5 outer folds.
The nested selected-C procedure scored Balanced Accuracy 0.3767 and Macro F1 0.3716. Fixed C=4 under that same outer evaluation scored Balanced Accuracy 0.3726 and Macro F1 0.3701.
A fixed C=1 classifier, evaluated on the exact same untouched outer folds, scored Balanced Accuracy 0.3760 and Macro F1 0.3697; relative to fixed C=4 the differences were Balanced Accuracy +0.0033 and Macro F1 -0.0004.

| Metric | Fixed C=1 grouped OOF | Fixed C=4 grouped OOF |
|---|---:|---:|
| accuracy | 0.3761 | 0.3727 |
| balanced_accuracy | 0.3760 | 0.3726 |
| macro_f1 | 0.3697 | 0.3701 |

The C=1 all-training-data classifier converged at `776` iterations. Training score is intentionally not reported as generalization performance.

## Kaggle score status

The C=1 candidate was submitted to Kaggle and received public score **0.345**, compared with **0.341** for the original Phase 4 C=4 submission (+0.004, or 0.4 percentage points). The public score is an observed leaderboard result, not a hidden-label validation metric; no test labels were used to tune the candidate.

## Files

- `name_that_llm_frozen_c1_assets.zip`: independent offline Kaggle asset bundle.
- `validation/`: nested grouped CV scores, fold predictions, and summary.
- The submission notebook is maintained once at `notebooks/kaggle_submission_candidate_c1.ipynb`.
