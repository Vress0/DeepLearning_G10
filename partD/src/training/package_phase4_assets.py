"""Create self-contained pretrained model assets for offline Kaggle inference."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "outputs/phase4/final_model"
ASSET_DIR = ROOT / "outputs/phase4/kaggle_model_assets"
CACHE_SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--microsoft--deberta-v3-small/snapshots/a36c739020e01763fe789b4b85e2df55d6180012"
MODEL_FILES = ["config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    final_summary_path = FINAL_DIR / "training_summary.json"
    final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
    final_summary["classifier_file_bytes"] = (FINAL_DIR / "classifier.joblib").stat().st_size
    final_summary["training_embeddings_file_bytes"] = (FINAL_DIR / "training_embeddings.npy").stat().st_size
    final_summary_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    if ASSET_DIR.exists():
        shutil.rmtree(ASSET_DIR)
    model_dir = ASSET_DIR / "pretrained_model"
    model_dir.mkdir(parents=True)
    files = []
    for name in MODEL_FILES:
        source = CACHE_SNAPSHOT / name
        if not source.is_file() or source.is_symlink() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Expected a real, non-empty cached model file: {source}")
        target = model_dir / name
        shutil.copy2(source, target)
        files.append(target)
    for name in ("classifier.joblib", "label_classes.json", "training_config.yaml", "training_summary.json"):
        source = FINAL_DIR / name
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Final model artifact missing: {source}")
        target = ASSET_DIR / name
        shutil.copy2(source, target)
        files.append(target)
    classifier = joblib.load(ASSET_DIR / "classifier.joblib")
    config = json.loads((ASSET_DIR / "training_summary.json").read_text(encoding="utf-8"))
    model_files_bytes = sum((model_dir / name).stat().st_size for name in MODEL_FILES)
    config["pretrained_model_snapshot"] = "a36c739020e01763fe789b4b85e2df55d6180012"
    config["pretrained_model_files_bytes"] = model_files_bytes
    config["classifier_file_bytes"] = (ASSET_DIR / "classifier.joblib").stat().st_size
    config["embedding_file_bytes"] = (FINAL_DIR / "training_embeddings.npy").stat().st_size
    (ASSET_DIR / "training_summary.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    inference_config = {
        "model_name": config["model_name"],
        "tokenizer_name": config["tokenizer_name"],
        "max_length": config["max_length"],
        "pooling": config["pooling"],
        "embedding_dimension": config["embedding_dimension"],
        "classifier": config["classifier"],
        "sklearn_version": __import__("sklearn").__version__,
        "joblib_version": joblib.__version__,
    }
    inference_path = ASSET_DIR / "training_config.json"
    inference_path.write_text(json.dumps(inference_config, indent=2), encoding="utf-8")
    files.append(inference_path)
    manifest = [
        "# Kaggle model asset manifest",
        "",
        "This directory is a self-contained, offline inference bundle for `notebooks/kaggle_submission.ipynb`.",
        "",
        f"- Model: `{config['model_name']}`",
        f"- Hugging Face snapshot: `{config['pretrained_model_snapshot']}`",
        f"- Pretrained architecture files: `{model_dir.name}/` (complete copied files, not Hugging Face symlinks)",
        f"- Pretrained/tokenizer file total: {model_files_bytes:,} bytes",
        f"- Classifier: `classifier.joblib` (scikit-learn {inference_config['sklearn_version']})",
        f"- Classifier file size: {config['classifier_file_bytes']:,} bytes; training embeddings: {config['embedding_file_bytes']:,} bytes",
        "- Label ordering: `label_classes.json`",
        "- Inference settings: `training_config.json`",
        "- Training record: `training_summary.json`",
        f"- Model dimension: {config['embedding_dimension']}; max length: {config['max_length']}; pooling: attention-mask mean",
        "- Network access is not required by the notebook; Hugging Face loading uses `local_files_only=True`.",
        "",
        "## Files and SHA-256",
        "",
        "| Relative path | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for path in files:
        manifest.append(f"| `{path.relative_to(ASSET_DIR).as_posix()}` | {path.stat().st_size} | `{sha256(path)}` |")
    (ASSET_DIR / "ASSET_MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    shutil.copy2(ASSET_DIR / "ASSET_MANIFEST.md", ROOT / "outputs/phase4/ASSET_MANIFEST.md")
    zip_path = ROOT / "outputs/phase4/kaggle_model_assets.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in sorted(ASSET_DIR.rglob("*")):
            if path.is_file():
                bundle.write(path, Path("name-that-llm-frozen-model") / path.relative_to(ASSET_DIR))
    with zipfile.ZipFile(zip_path) as bundle:
        bad = bundle.testzip()
        if bad:
            raise RuntimeError(f"Archive CRC check failed at {bad}")
    print(json.dumps({"asset_dir": str(ASSET_DIR), "file_count": len(files), "zip": str(zip_path), "zip_bytes": zip_path.stat().st_size, "zip_crc": "ok", "classes": len(classifier.classes_)}, indent=2))


if __name__ == "__main__":
    main()
