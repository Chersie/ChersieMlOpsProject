from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt

from imdb_classifier.utils.paths import ensure_dir


@dataclass
class MetricsHistory:
    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    train_f1: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)


def save_plots(history: MetricsHistory, output_dir: Path) -> list[Path]:
    ensure_dir(output_dir)
    created: list[Path] = []

    def _plot(y1, y2, title: str, y_label: str, filename: str):
        plt.figure()
        plt.plot(history.epochs, y1, label="train")
        plt.plot(history.epochs, y2, label="val")
        plt.title(title)
        plt.xlabel("epoch")
        plt.ylabel(y_label)
        plt.legend()
        path = output_dir / filename
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        created.append(path)

    if history.epochs:
        _plot(history.train_loss, history.val_loss, "Loss", "loss", "loss.png")
        _plot(history.train_acc, history.val_acc, "Accuracy", "acc", "accuracy.png")
        _plot(history.train_f1, history.val_f1, "F1", "f1", "f1.png")

    return created
