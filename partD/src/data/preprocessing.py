"""Data loading, validation, leakage-safe grouping and Kaggle output helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

TRAIN_COLUMNS = {"id", "prompt_id", "text", "model"}
TEST_COLUMNS = {"id", "text"}


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).replace("\u0000", " ").split())


def validate_schema(frame: pd.DataFrame, required: Iterable[str], name: str = "data") -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def load_dataset(path: str | Path, train: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    frame = pd.read_csv(path)
    validate_schema(frame, TRAIN_COLUMNS if train else TEST_COLUMNS, path.name)
    frame = frame.copy()
    frame["text"] = frame["text"].map(clean_text)
    if train:
        frame = frame.dropna(subset=["prompt_id", "model"]).reset_index(drop=True)
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["model"] = frame["model"].astype(str)
    return frame


def make_submission(test: pd.DataFrame, predictions: Iterable[str], output_path: str | Path) -> pd.DataFrame:
    """Write the exact Kaggle schema (id, model), preserving test row order."""
    if "id" not in test.columns:
        raise ValueError("test data must contain id")
    prediction_list = list(predictions)
    if len(prediction_list) != len(test):
        raise ValueError("number of predictions does not match test rows")
    submission = pd.DataFrame({"id": test["id"].values, "model": prediction_list})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
