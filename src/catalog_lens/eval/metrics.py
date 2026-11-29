"""Shared classification metrics and plotting."""
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def macro_f1(y_true, y_pred, labels: Sequence[str] | None = None) -> float:
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def compute_metrics(y_true, y_pred, labels: Sequence[str]) -> dict:
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(labels)
        },
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion(cm, labels: Sequence[str], path: str | Path, title: str = "") -> None:
    cm = np.asarray(cm)
    row_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{row_norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if row_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title or "Confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_eval(name: str, y_true, y_pred, labels, results_dir: Path, extra: dict | None = None) -> dict:
    """Compute metrics, write results/{name}.json and results/{name}_cm.png, and save predictions."""
    m = compute_metrics(y_true, y_pred, labels)
    if extra:
        m.update(extra)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(m, indent=2))
    plot_confusion(m["confusion_matrix"], labels, results_dir / f"{name}_cm.png", title=name)
    preds_dir = results_dir / "preds"
    preds_dir.mkdir(exist_ok=True)
    np.save(preds_dir / f"{name}.npy", np.asarray(y_pred, dtype=object), allow_pickle=True)
    return m
