"""Build an isolated C=1 Phase 4 candidate bundle and Kaggle notebook."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
PHASE4 = ROOT / "outputs/phase4"
VALIDATION = ROOT / "outputs/phase4_candidates/c1_nested/validation"
OUT = ROOT / "outputs/phase4_candidates/c1_nested"
SOURCE_ASSETS = PHASE4 / "kaggle_model_assets"
SOURCE_ASSET_ZIP = PHASE4 / "kaggle_model_assets.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for required in (
        SOURCE_ASSET_ZIP,
        PHASE4 / "final_model/training_embeddings.npy",
        VALIDATION / "nested_search_summary.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)

    staging_root = Path(tempfile.mkdtemp(prefix="phase4_candidate_c1_"))
    with zipfile.ZipFile(SOURCE_ASSET_ZIP) as source_archive:
        bad_member = source_archive.testzip()
        if bad_member:
            raise RuntimeError(f"Source Phase 4 ZIP integrity failure: {bad_member}")
        for member in source_archive.infolist():
            target = (staging_root / member.filename).resolve()
            if not target.is_relative_to(staging_root.resolve()):
                raise ValueError(f"Unsafe path in source model ZIP: {member.filename}")
        source_archive.extractall(staging_root)
    source_asset_root = staging_root / "name-that-llm-frozen-model"
    if not (source_asset_root / "pretrained_model/config.json").is_file():
        raise FileNotFoundError(f"Incomplete source assets in {SOURCE_ASSET_ZIP}")
    asset_root = staging_root / "name-that-llm-frozen-model-c1"
    source_asset_root.rename(asset_root)

    x = np.load(PHASE4 / "final_model/training_embeddings.npy", mmap_mode="r")
    train = pd.read_csv(ROOT / "train.csv")
    labels = sorted(train["model"].astype(str).unique().tolist())
    y = train["model"].astype(str).map({name: i for i, name in enumerate(labels)}).to_numpy()
    if x.shape != (len(y), 768):
        raise ValueError(f"Embedding/label alignment mismatch: {x.shape} vs {len(y)}")
    classifier = LogisticRegression(
        C=1.0, max_iter=5000, class_weight="balanced", solver="lbfgs", random_state=42,
    )
    with threadpool_limits(limits=1):
        classifier.fit(x, y)
    if classifier.classes_.tolist() != list(range(len(labels))):
        raise ValueError("Fitted classifier class order does not match alphabetical label mapping")
    joblib.dump(classifier, asset_root / "classifier.joblib")

    config_path = asset_root / "training_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["classifier"].update({"C": 1.0, "max_iter": 5000})
    config["sklearn_version"] = sklearn.__version__
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    yaml_path = asset_root / "training_config.yaml"
    yaml_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    yaml_config["classifier"].update({"C": 1.0, "max_iter": 5000})
    yaml_path.write_text(yaml.safe_dump(yaml_config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    summary_path = asset_root / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["classifier"].update({"C": 1.0, "max_iter": 5000})
    summary["note"] = (
        "Independent C=1 Phase 4 candidate fit on all labelled training rows. "
        "Its full-data training score is not a generalization estimate. The C selection policy "
        "was evaluated by nested prompt-group CV; see CANDIDATE_REPORT.md."
    )
    summary["classifier_n_iter"] = int(classifier.n_iter_[0])
    summary["classifier_converged"] = bool(classifier.n_iter_[0] < 5000)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    files = sorted(p for p in asset_root.rglob("*") if p.is_file() and p.name != "ASSET_MANIFEST.md")
    manifest = [
        "# Kaggle model asset manifest — C=1 candidate",
        "",
        "Candidate based on `microsoft/deberta-v3-small`; original Phase 4 assets are unchanged.",
        "Classifier: `LogisticRegression(C=1, max_iter=5000, class_weight=balanced, solver=lbfgs, random_state=42)`, fit on all 2,699 labelled rows.",
        "Pretrained model and tokenizer files are copied unchanged from the Phase 4 package.",
        "",
        "| Relative path | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for path in files:
        manifest.append(f"| `{path.relative_to(asset_root).as_posix()}` | {path.stat().st_size} | `{sha256(path)}` |")
    (asset_root / "ASSET_MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")

    archive_path = OUT / "name_that_llm_frozen_c1_assets.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for path in sorted(p for p in asset_root.rglob("*") if p.is_file()):
            archive.write(path, Path("name-that-llm-frozen-model-c1") / path.relative_to(asset_root))
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP integrity failure: {bad_member}")

    nested = json.loads((VALIDATION / "nested_search_summary.json").read_text(encoding="utf-8"))
    lines = [
        "# Phase 4 C=1 submission candidate",
        "",
        "## Why this candidate exists",
        "",
        "This is a separate candidate bundle and Kaggle submission notebook. The original Phase 4 classifier, ZIP, and notebook remain unchanged.",
        "The DeBERTa backbone, tokenizer, max length, pooling, embedding precision policy, labels, and preprocessing are unchanged. Only the Logistic Regression C and iteration limit differ.",
        "",
        "## Grouped validation evidence",
        "",
        "A nested prompt-grouped CV used the original five outer splits. Within each outer training partition, C was selected from 1, 2, and 4 by four-fold StratifiedGroupKFold. The selected values were `" + ", ".join(map(str, nested["outer_selected_C"])) + "`; C=1 was selected in 3/5 outer folds.",
        f"The nested selected-C procedure scored Balanced Accuracy {nested['nested_selected_outer_oof']['balanced_accuracy']:.4f} and Macro F1 {nested['nested_selected_outer_oof']['macro_f1']:.4f}. Fixed C=4 under that same outer evaluation scored Balanced Accuracy {nested['fixed_C4_outer_oof']['balanced_accuracy']:.4f} and Macro F1 {nested['fixed_C4_outer_oof']['macro_f1']:.4f}.",
        f"A fixed C=1 classifier, evaluated on the exact same untouched outer folds, scored Balanced Accuracy {nested['fixed_C1_outer_oof']['balanced_accuracy']:.4f} and Macro F1 {nested['fixed_C1_outer_oof']['macro_f1']:.4f}; relative to fixed C=4 the differences were Balanced Accuracy {nested['fixed_C1_minus_fixed_C4']['balanced_accuracy']:+.4f} and Macro F1 {nested['fixed_C1_minus_fixed_C4']['macro_f1']:+.4f}.",
        "",
        "",
        "| Metric | Fixed C=1 grouped OOF | Fixed C=4 grouped OOF |",
        "|---|---:|---:|",
    ]
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        c1 = float(nested["fixed_C1_outer_oof"][metric])
        c4 = float(nested["fixed_C4_outer_oof"][metric])
        lines.append(f"| {metric} | {c1:.4f} | {c4:.4f} |")
    lines += [
        "",
        "The C=1 all-training-data classifier converged at `" + str(int(classifier.n_iter_[0])) + "` iterations. Training score is intentionally not reported as generalization performance.",
        "",
        "## Kaggle score status",
        "",
        "No competition prediction was submitted during packaging. The public Kaggle score is unknown until `notebooks/kaggle_submission_candidate_c1.ipynb` is run and submitted through Kaggle. OOF metrics are not leaderboard scores, and no hidden labels were used.",
        "",
        "## Files",
        "",
        "- `name_that_llm_frozen_c1_assets.zip`: independent offline Kaggle asset bundle.",
        "- The submission notebook is maintained once at `notebooks/kaggle_submission_candidate_c1.ipynb`.",
        "- `validation/`: nested grouped CV scores, fold predictions, and summary.",
    ]
    (OUT / "CANDIDATE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.rmtree(staging_root)
    print(json.dumps({
        "candidate_dir": str(OUT),
        "archive": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "classifier_C": classifier.C,
        "classifier_max_iter": classifier.max_iter,
        "classifier_n_iter": int(classifier.n_iter_[0]),
        "nested_selected_C": nested["outer_selected_C"],
        "nested_balanced_accuracy": nested["nested_selected_outer_oof"]["balanced_accuracy"],
        "fixed_C1_balanced_accuracy_outer_oof": nested["fixed_C1_outer_oof"]["balanced_accuracy"],
        "fixed_C4_balanced_accuracy_outer_oof": nested["fixed_C4_outer_oof"]["balanced_accuracy"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
