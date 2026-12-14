# Phase 4 — Final model and Kaggle first submission

## Objective and model selection

Phase 4 converts the Phase 3 best standalone model into a final all-data inference package. Frozen DeBERTa + Logistic Regression was selected from the grouped five-fold results; Phase 3 metrics are reproduced below unchanged.

| Phase 3 method | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.3138 | 0.3137 | 0.3057 |
| Frozen DeBERTa + Logistic Regression | 0.3716 | 0.3715 | 0.3689 |
| Full fine-tuning | 0.2227 | 0.2226 | 0.1927 |
| LoRA | 0.1386 | 0.1386 | 0.1050 |

These are Phase 3 grouped OOF results, not Kaggle test scores. Phase 4 did not rerun five-fold validation or use OOF predictions to fit the final model.

## Final all-data fit

- Data: all 2,699 rows from `train.csv`, 150 prompt groups and 18 observed classes. The 3-row `data/local_preview/test_preview.csv` was used only for inference validation.
- Encoder/tokenizer: `microsoft/deberta-v3-small`; full Transformer parameters frozen, encoder in eval mode.
- Tokenization: padding and truncation, maximum length 384.
- Embeddings: 768 dimensions; attention-mask weighted mean pooling; padding tokens excluded; no L2 normalization; extraction batch 16; CUDA FP16 autocast.
- Classifier: `LogisticRegression(C=4, max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=42)`.
- Label order: the alphabetical 18-class order is explicitly saved in `label_classes.json` and checked against classifier class indices.
- Device: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB); Python 3.12.14; PyTorch 2.11.0+cu128 (CUDA runtime 12.8); Transformers 5.27.0; scikit-learn 1.9.1.
- Feature extraction took approximately 9.2 seconds; the recorded full run was approximately 29.5 seconds. The classifier is 52,270 bytes; training embeddings are 8,291,456 bytes.

The final fit completed, but scikit-learn warned that `lbfgs` reached 2,000 iterations without convergence. The Phase 3 parameters were kept unchanged as requested; this warning is recorded for a later fold-based convergence review. The all-data fit has no independent validation score.

Files are in `final_model/`: `classifier.joblib`, `label_classes.json`, `training_config.yaml`, `training_summary.json`, `training_embeddings.npy`, `train_row_mapping.csv`, and `training.log`.

## Offline assets

The complete DeBERTa checkpoint and tokenizer files were copied from Hugging Face cache snapshot `a36c739020e01763fe789b4b85e2df55d6180012`. The copied files are ordinary readable files, not cache symlinks. Both `AutoTokenizer` and `AutoModel` loaded from the packaged folder with local files only. The Transformers load report lists unused masked-language-modeling head weights from the pretraining checkpoint; the DeBERTa encoder weights loaded successfully, as in the Phase 3 setup.

- ZIP: `outputs/phase4/kaggle_model_assets.zip` (263,458,676 bytes; ZIP CRC validation passed). Its redundant extracted copy was removed after confirming all ten files match the ZIP hashes.
- Total pretrained model/tokenizer files: 288,524,515 bytes.
- Manifest with file purposes, byte sizes and SHA-256 hashes: `outputs/phase4/ASSET_MANIFEST.md` and a copy inside the asset folder.

## Notebook and local validation

`notebooks/kaggle_submission.ipynb` is self-contained and has seven code cells: environment check, input discovery, local-only model loading, masked mean-pooling inference, prediction, Parquet creation, and read-back validation. It has no project-module imports or Hugging Face download calls, and supports CPU fallback. `pyarrow` 26.0.1 was installed in the existing `name-that-llm-gpu` environment and added to `requirements.txt`.

The notebook code cells were run in order in the existing GPU environment against `data/local_preview/test_preview.csv` and the packaged model assets. This is a three-row local smoke-test preview, not the official competition test set. A temporary `submission.parquet` (1,736 bytes) was generated and successfully read back. All checks passed: exactly `id` and `model`, three rows, no nulls, unique IDs, exact source ID order, labels in the saved 18-class list, and matching predictions after Parquet reload. The observed three predictions were one each for `claude-opus-4-8`, `gpt-5.6-terra`, and `gemini-3.7-flash`. The temporary preview and ZIP extraction copies were removed after validation.

This small preview validates the pipeline only. It is not an estimate of competition performance or hidden-test score.

## Label and submission status

All 18 label strings in training data match the Phase 3 saved class mapping, and inference validates predictions against that mapping. An independent comparison with a separately published official Kaggle label schema was not available in the local project and has not been claimed here. Before the official upload, compare the saved `label_classes.json` with the competition's current allowed-label list; stop if any label differs.

Original Phase 4 public score: `0.341`. Separate C=1 candidate public score: `0.345` (+`0.004`, 0.4 percentage points; reported by the project owner). Kaggle runtime parity remains unverified.

## Kaggle upload steps

1. Create a Kaggle Dataset and upload the single file `outputs/phase4/kaggle_model_assets.zip`. Kaggle does not need to upload a local folder: the submission Notebook searches attached inputs for this ZIP, checks its CRC, and extracts it into `/kaggle/working/phase4_model_assets/`. The ZIP contains the expected `name-that-llm-frozen-model/` wrapper with `classifier.joblib`, `label_classes.json` and `pretrained_model/` inside.
2. In a new Notebook for the Name That LLM competition, attach the competition data and the model-assets Dataset.
3. Import `notebooks/kaggle_submission.ipynb`, confirm the mounted dataset folder matches the default variable in Cell 2, and enable GPU if desired.
4. Turn Internet Off and run all cells. The notebook should save `/kaggle/working/submission.parquet`; download it or submit it through the competition's supported Notebook flow.
5. Confirm Kaggle's submission page accepts the file and record the resulting score separately. Do not treat the local three-row smoke test as a competition submission result.

## Errors and resolutions

- `pyarrow` was absent initially; installed version 26.0.1 into the existing project GPU environment so Parquet generation/read-back works.
- `nbformat`/`nbclient` were not installed, and a package-index attempt was blocked by restricted network access. The seven code cells were instead compiled and executed directly, in order, from the `.ipynb` JSON; the notebook contains no outputs, preserving a clean Kaggle notebook.
- Kaggle input setup initially exposed only `classifier.joblib`, because the UI could not upload a folder as expected. The Notebook now also supports a Dataset containing only `kaggle_model_assets.zip`; after adding that ZIP to the Dataset, create/publish a new Dataset version and attach the updated version to the Notebook.
- The first asset packaging pass used a non-existent scikit-learn `n_classes_` attribute for its final print. Replaced it with `len(classifier.classes_)`; packaging and archive CRC validation then passed.
- The final classifier emitted the convergence warning noted above. The classifier settings were not changed.

## Phase 4 status

| Item | Status |
|---|---|
| All-data final model fit | Completed |
| Offline pretrained model and tokenizer bundle | Completed and checksum documented |
| Kaggle Notebook creation | Completed; seven cells syntax-checked and executed locally |
| Preview Parquet generation and validation | Completed; three-row pipeline smoke test |
| Independent official-label schema comparison | Pending manual Kaggle schema check |
| Original Kaggle public score | 0.3410 (reported) |
| C=1 candidate Kaggle public score | 0.345 (reported) |
| Hidden-test score | Not available |
