import numpy as np

from src.metrics import classification_metrics, new_class_metrics


def test_excluded_class_does_not_cap_macro_f1():
    y = np.array([0, 1, 2, 0, 1, 2])
    labels_without_3 = [0, 1, 2]
    assert classification_metrics(y, y, labels_without_3)["f1_macro"] == 1.0
    assert classification_metrics(y, y, [0, 1, 2, 3])["f1_macro"] == 0.75


def test_new_class_metrics():
    target = 2
    y_true = np.array([0, 0, 1, 1, 2, 2])
    base = np.array([0, 1, 1, 1, 0, 1])       # ResNet never predicts the target
    corrected = np.array([2, 1, 1, 1, 2, 1])  # one correct old object damaged, one target found
    metrics = new_class_metrics(y_true, base, corrected, target, [0, 1])
    assert metrics["target_recall"] == 0.5
    assert metrics["target_precision"] == 0.5
    assert metrics["old_damage_rate"] == 1 / 3
    assert metrics["old_false_alarm_rate"] == 1 / 4
    assert metrics["old_f1_macro_delta"] < 0
