# Kaggle model asset manifest

This directory is a self-contained, offline inference bundle for `notebooks/kaggle_submission.ipynb`.

- Model: `microsoft/deberta-v3-small`
- Hugging Face snapshot: `a36c739020e01763fe789b4b85e2df55d6180012`
- Pretrained architecture files: `pretrained_model/` (complete copied files, not Hugging Face symlinks)
- Pretrained/tokenizer file total: 288,524,515 bytes
- Classifier: `classifier.joblib` (scikit-learn 1.9.1)
- Classifier file size: 52,270 bytes; training embeddings: 8,291,456 bytes
- Label ordering: `label_classes.json`
- Inference settings: `training_config.json`
- Training record: `training_summary.json`
- Model dimension: 768; max length: 384; pooling: attention-mask mean
- Network access is not required by the notebook; Hugging Face loading uses `local_files_only=True`.

## Files and SHA-256

| Relative path | Bytes | SHA-256 |
|---|---:|---|
| `pretrained_model/config.json` | 578 | `b0bb1caf90a50aa67d1085130508dfbf8646ac5a11928305e280b07a36e100ae` |
| `pretrained_model/pytorch_model.bin` | 286059269 | `d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9` |
| `pretrained_model/spm.model` | 2464616 | `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd` |
| `pretrained_model/tokenizer_config.json` | 52 | `3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d` |
| `classifier.joblib` | 52270 | `2c65cb11e5afc7ea6ab84cfc8f114f77ebf456a233c0cd5043a39dabcc0efaf3` |
| `label_classes.json` | 363 | `7b544920ac3cefa46e6c4e68044b4742c05fdcb165e6910dcf4ae72211679b98` |
| `training_config.yaml` | 766 | `65b8a4aab0dbaf7216536bb49a48ca7daff63de326dcf54d319cc73b022daa69` |
| `training_summary.json` | 2267 | `100f257fca58af40e2e723e6ec19639597c3317bd8e9c84985a63690e5945d38` |
| `training_config.json` | 431 | `bb6d5502c432d16d0ada4b6ee5da464d5b016d81fa316e2de9939606502b7ff8` |
