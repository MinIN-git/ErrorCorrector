"""Figures as (fig, ax): nothing is shown or saved implicitly."""
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve


def confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int],
    class_names: Sequence[str] | None = None,
    normalize: str | None = None,
    title: str = "Confusion matrix",
):
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels), normalize=normalize)
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=".2f" if normalize else "d",
        xticks_rotation=45,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def roc_figure(is_positive: np.ndarray, scores: np.ndarray, title: str = "ROC"):
    fpr, tpr, _ = roc_curve(is_positive, scores)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(is_positive, scores):.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    return fig


def score_distribution_figure(
    is_positive: np.ndarray,
    scores: np.ndarray,
    title: str = "Corrector score",
    labels: tuple[str, str] = ("Old classes", "New class"),
):
    fig, ax = plt.subplots(figsize=(9, 5))
    for mask, label in ((~is_positive, labels[0]), (is_positive, labels[1])):
        ax.hist(scores[mask], bins=50, alpha=0.55, density=True, label=label)
    ax.axvline(0.0, color="black", linestyle="--", label="Threshold")
    ax.set(title=title, xlabel="Score (> 0 = new class)", ylabel="Density")
    ax.legend()
    return fig


def projection_figure(
    groups: dict[str, np.ndarray],
    title: str = "Projection",
    axis_prefix: str = "PC",
):
    """Scatter of the first two coordinates for each named group of points."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, points in groups.items():
        ax.scatter(points[:, 0], points[:, 1], s=8, alpha=0.5, label=name)
    ax.set(title=title, xlabel=f"{axis_prefix}-1", ylabel=f"{axis_prefix}-2")
    ax.legend()
    ax.grid(True)
    return fig


def metric_vs_param_figure(frame, x: str, y: str, hue: str, title: str | None = None):
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, group in frame.sort_values(x).groupby(hue):
        ax.plot(group[x], group[y], marker="o", label=str(name))
    ax.set(title=title or f"{y} vs {x}", xlabel=x, ylabel=y)
    ax.legend()
    ax.grid(True)
    return fig


def training_curves_figure(
    history: list[dict[str, float]],
    select_by: str,
    best_epoch: int,
    stop_reason: str,
    title: str = "Training",
):
    """Key metric (the one used to pick the epoch) and losses per epoch, best epoch marked."""
    epochs = [record["epoch"] for record in history]
    fig, (ax_metric, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))

    key = select_by if select_by != "last" else "val_f1_macro"
    for name in dict.fromkeys([key, "val_f1_macro", "val_accuracy"]):
        if name != "val_loss":
            ax_metric.plot(epochs, [record[name] for record in history], marker="o",
                           linewidth=2.5 if name == key else 1.2, label=name)
    ax_metric.set(xlabel="Epoch", ylabel="Validation metric", title=f"Selection: {select_by}")

    ax_loss.plot(epochs, [record["train_loss"] for record in history], marker="o", label="train_loss")
    ax_loss.plot(epochs, [record["val_loss"] for record in history], marker="x",
                 linewidth=2.5 if key == "val_loss" else 1.2, label="val_loss")
    ax_loss.set(xlabel="Epoch", ylabel="Loss", title="Loss")

    for ax in (ax_metric, ax_loss):
        ax.axvline(best_epoch, color="black", linestyle="--", label=f"saved epoch {best_epoch}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True)
        ax.legend()
    fig.suptitle(f"{title}: {len(epochs)} epochs, stop = {stop_reason}")
    fig.tight_layout()
    return fig
