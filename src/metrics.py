"""Evaluation shared by every method: accuracy, macro precision / recall / F1,
QWK, confusion matrix.

Usage:
    from src.metrics import evaluate, plot_confusion
    evaluate(y_true, y_pred)
    # {'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'qwk'}
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from .data import GRADE_NAMES

LABELS = list(range(len(GRADE_NAMES)))


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Precision, recall and F1 are macro averages: every grade counts equally,
    so a model that predicts only the majority class (grade 0) scores low even
    with ~49 % accuracy. QWK penalises errors by how far apart the grades are
    (predicting 4 for a 0 costs most)."""
    macro = dict(labels=LABELS, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, **macro),
        "macro_recall": recall_score(y_true, y_pred, **macro),
        "macro_f1": f1_score(y_true, y_pred, **macro),
        "qwk": cohen_kappa_score(y_true, y_pred, labels=LABELS, weights="quadratic"),
    }


def plot_confusion(y_true, y_pred, title: str = "", ax=None, labels=None):
    """Confusion matrix; each cell shows the count and the % of its true row."""
    labels = labels if labels is not None else LABELS
    names = [GRADE_NAMES[i] for i in labels] if labels == LABELS else [str(l) for l in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if pct[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    return ax
