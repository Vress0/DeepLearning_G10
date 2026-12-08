"""Collect comparable metrics from experiment JSON files."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd


def collect_metrics(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("**/*metrics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8")); rows.append({"model": path.stem.replace("_metrics", ""), **{k: data.get(k) for k in ("accuracy", "balanced_accuracy", "f1_macro", "fold_balanced_accuracy_mean")}})
        except (OSError, json.JSONDecodeError):
            continue
    return pd.DataFrame(rows)
