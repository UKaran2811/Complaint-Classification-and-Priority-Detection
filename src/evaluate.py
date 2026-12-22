"""
evaluate.py — shared plotting helpers used across all three models, so the
report's figures look consistent. Not run standalone; import what you need.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def plot_model_comparison(results: dict, metric: str, title: str, save_path=None):
    """
    results = {
      "Baseline (TF-IDF)": {"accuracy": .., "macro_f1": ..},
      "Embeddings+SVM": {...},
      "Multi-task DistilBERT": {...},
    }
    """
    models = list(results.keys())
    values = [results[m][metric] for m in models]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(models, values, color=["#94a3b8", "#60a5fa", "#1d4ed8"][:len(models)])
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved {save_path}")
    return fig


def build_results_table(results: dict) -> str:
    """Markdown table you can paste straight into the report / paper."""
    lines = ["| Model | Task | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    for model_name, tasks in results.items():
        for task_name, metrics in tasks.items():
            lines.append(f"| {model_name} | {task_name} | {metrics['accuracy']:.3f} | {metrics['macro_f1']:.3f} |")
    return "\n".join(lines)
