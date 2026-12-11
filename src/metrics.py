"""All metrics in one place. Labels are always passed explicitly."""
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int],
) -> dict:
    """Accuracy, macro-F1 and per-class F1 over the given `labels` only."""
    labels = list(labels)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(np.mean(per_class)),
        "f1_per_class": {label: float(value) for label, value in zip(labels, per_class)},
    }


def power(new: float, baseline: float) -> float:
    """Correction power P_c = F1(new pipeline) / F1(baseline trained on all classes)."""
    return float(new / baseline) if baseline else float("nan")


def binary_metrics(is_positive: np.ndarray, scores: np.ndarray, threshold: float = 0.0) -> dict:
    """Separator quality on a hold-out set; `scores > threshold` means positive."""
    is_positive = np.asarray(is_positive, dtype=bool)
    predicted = np.asarray(scores) > threshold
    has_both = is_positive.any() and (~is_positive).any()
    return {
        "auc": float(roc_auc_score(is_positive, scores)) if has_both else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(is_positive, predicted)),
        "sensitivity": float(recall_score(is_positive, predicted, zero_division=0)),
        "specificity": float(recall_score(~is_positive, ~predicted, zero_division=0)),
        "precision": float(precision_score(is_positive, predicted, zero_division=0)),
    }


def new_class_metrics(
    y_true: np.ndarray,
    base_pred: np.ndarray,
    corrected_pred: np.ndarray,
    target: int,
    old_labels: Sequence[int],
) -> dict:
    """Answers two questions: did the corrector find the new class, and what did it break.

    * ``target_*``             - quality of finding the new class;
    * ``old_damage_rate``      - old-class objects that the ResNet got right and
      the corrector turned into the target;
    * ``old_false_alarm_rate`` - all old-class objects sent to the target;
    * ``old_f1_macro``         - macro-F1 over old classes after correction, and
      ``old_f1_macro_delta`` - its change w.r.t. the ResNet without the corrector.
    """
    is_old = y_true != target
    to_target = corrected_pred == target
    base_correct_old = is_old & (base_pred == y_true)
    old_after = classification_metrics(y_true, corrected_pred, old_labels)["f1_macro"]
    old_before = classification_metrics(y_true, base_pred, old_labels)["f1_macro"]
    is_target = ~is_old
    return {
        "target_recall": float(recall_score(is_target, to_target, zero_division=0)),
        "target_precision": float(precision_score(is_target, to_target, zero_division=0)),
        "target_f1": float(f1_score(is_target, to_target, zero_division=0)),
        "old_damage_rate": _rate(to_target & base_correct_old, base_correct_old),
        "old_false_alarm_rate": _rate(to_target & is_old, is_old),
        "old_f1_macro": old_after,
        "old_f1_macro_delta": old_after - old_before,
    }


def _rate(numerator: np.ndarray, denominator: np.ndarray) -> float:
    total = int(denominator.sum())
    return float(numerator.sum() / total) if total else float("nan")
