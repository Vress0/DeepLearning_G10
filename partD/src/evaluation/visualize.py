from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def save_confusion_matrix(matrix, labels, output_path: str | Path, title: str = "Confusion matrix") -> None:
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    size = max(8, min(18, len(labels) * 0.7))
    fig, ax = plt.subplots(figsize=(size, size * .85))
    sns.heatmap(matrix, annot=len(labels) <= 25, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout(); fig.savefig(output_path, dpi=180); plt.close(fig)


def save_loss_curve(history, output_path: str | Path) -> None:
    """Save training/validation loss curves from a DataFrame or list of dicts."""
    import pandas as pd
    frame = history if hasattr(history, "columns") else pd.DataFrame(history)
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for column, label in (("train_loss", "Training loss"), ("validation_loss", "Validation loss")):
        if column in frame: ax.plot(frame["epoch"], frame[column], marker="o", label=label)
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training history"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output_path, dpi=180); plt.close(fig)


def save_model_comparison(frame, output_path: str | Path) -> None:
    """Plot balanced accuracy for a model comparison table."""
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4)); sns.barplot(data=frame, x="model", y="balanced_accuracy", ax=ax)
    ax.tick_params(axis="x", rotation=30); ax.set_title("Model comparison"); fig.tight_layout(); fig.savefig(output_path, dpi=180); plt.close(fig)
