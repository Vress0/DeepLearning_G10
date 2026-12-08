# Experiment plan

1. Run the grouped TF-IDF baseline and inspect per-class recall.
2. Run frozen Transformer embeddings followed by Logistic Regression.
3. Compare full fine-tuning with LoRA at learning rates `2e-5` and `1e-4`.
4. Repeat with batch sizes 8/16 and 3/5 epochs.
5. Select by grouped validation balanced accuracy, then retrain on all labelled rows and create a submission.

Every run should retain its YAML config, fold assignments, metrics JSON, confusion matrix and predictions. Do not fit a vectorizer or normalizer on validation data.
