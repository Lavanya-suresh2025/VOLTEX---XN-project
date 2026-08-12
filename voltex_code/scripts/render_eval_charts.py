"""Render the confusion-matrix and calibration-curve figures for the deck.

``src/eval/backtest.run_validation`` regenerates the ROC and PR curves, but the
other two Model Validation figures had no generating code and drifted out of
sync with the artifacts they describe. Both are drawn here from the CSVs the
classifier writes, so a retrain plus this script always agree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SOURCE = PROJECT_ROOT / "models"
DESTINATION = PROJECT_ROOT / "models/eval"
TIER_NAMES = ("Normal", "Moderate", "High", "Critical")


def render_confusion_matrix() -> Path:
    frame = pd.read_csv(SOURCE / "confusion_matrix_test.csv", index_col=0)
    counts = frame.to_numpy()

    fig, ax = plt.subplots(figsize=(6.5, 5))
    image = ax.imshow(counts, cmap="Blues")
    fig.colorbar(image, ax=ax)
    # Flip the label colour on dark cells so every count stays readable.
    midpoint = counts.max() / 2
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            ax.text(column, row, f"{counts[row, column]:d}", ha="center", va="center",
                    color="white" if counts[row, column] > midpoint else "black")
    ax.set_xticks(range(len(TIER_NAMES)), TIER_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(TIER_NAMES)), TIER_NAMES)
    ax.set_title("2018 ticker-level confusion matrix")
    fig.tight_layout()
    path = DESTINATION / "confusion_matrix.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def render_calibration_curve() -> Path:
    frame = pd.read_csv(SOURCE / "calibration_curve_test.csv")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="_perfect")
    for class_id, group in frame.groupby("class_id"):
        ax.plot(group["mean_predicted_probability"], group["fraction_positive"],
                marker="o", label=f"class {class_id}")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Calibration curve")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = DESTINATION / "calibration_curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for path in (render_confusion_matrix(), render_calibration_curve()):
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
