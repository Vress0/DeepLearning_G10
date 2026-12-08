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
