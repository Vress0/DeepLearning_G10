"""Kaggle submission schema checks."""
from __future__ import annotations
from pathlib import Path
import pandas as pd


def validate_submission(path: str | Path, test_path: str | Path | None = None) -> pd.DataFrame:
    submission = pd.read_csv(path)
    if list(submission.columns) != ["id", "model"]:
        raise ValueError(f"Expected columns ['id', 'model'], got {submission.columns.tolist()}")
    if submission["id"].isna().any() or submission["model"].isna().any():
        raise ValueError("Submission contains missing id or model values")
    if submission["id"].duplicated().any():
        raise ValueError("Submission contains duplicate ids")
    if test_path is not None:
        test = pd.read_csv(test_path)
        if len(submission) != len(test): raise ValueError("Submission row count differs from test.csv")
        if submission["id"].tolist() != test["id"].tolist(): raise ValueError("Submission ids/order differ from test.csv")
    return submission
