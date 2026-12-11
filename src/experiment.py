"""Shared experiment logic for scripts and notebooks.

    data = prepare_target_data("cifar10", target=9)
    corrector = ErrorCorrector(CorrectorConfig(separator="lda", n_clusters=10))
    metrics, predictions = evaluate_corrector(corrector, data)

MLflow layout (scripts/run_experiments.py): one parent run per sweep with the
summary table, one nested run per target with metrics of every corrector.

Protocol for one target class T:

* the excluded model (trained without T) gives features of
  - negatives: old classes from the ``corrector_fit`` part,
  - positives: class T outside the ``test`` part,
  - test: class T + sub-sampled old classes from the ``test`` part;
* the corrector is fitted on negatives vs positives;
* every quality number is computed on the test set, which neither the
  corrector nor any ResNet (baseline included) has seen.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch

from src.corrector import CorrectorConfig, ErrorCorrector
from src.data import build_pool, get_dataset_config, load_or_create_split, target_subsets
from src.features import cached_features, file_hash
from src.metrics import binary_metrics, classification_metrics, new_class_metrics, power
from src.models import load_resnet18, resolve_checkpoint
from src.plots import confusion_matrix_figure
from src.tracking import log_metrics, metric_key


@dataclass
class FeatureSet:
    indices: np.ndarray
    features: np.ndarray
    preds: np.ndarray
    labels: np.ndarray


@dataclass
class TargetData:
    dataset: str
    target: int
    split_id: str
    test_target_share: float | None
    class_names: tuple[str, ...]
    negative: FeatureSet = field(repr=False)
    positive: FeatureSet = field(repr=False)
    test: FeatureSet = field(repr=False)
    baseline_test_preds: np.ndarray = field(repr=False)
    # "<file>@<sha1[:12]>" of the backbones used; matches tag checkpoint_sha of the training run.
    checkpoints: dict[str, str] = field(default_factory=dict)

    @property
    def target_name(self) -> str:
        return self.class_names[self.target]

    @property
    def all_labels(self) -> list[int]:
        return list(range(len(self.class_names)))

    @property
    def old_labels(self) -> list[int]:
        return [label for label in self.all_labels if label != self.target]

    def as_params(self) -> dict:
        return {
            "dataset": self.dataset,
            "target": self.target,
            "target_name": self.target_name,
            "split_id": self.split_id,
            "test_target_share": self.test_target_share,
            "n_negative": len(self.negative.labels),
            "n_positive": len(self.positive.labels),
            "n_test": len(self.test.labels),
            "n_test_target": int((self.test.labels == self.target).sum()),
            **{f"{role}_checkpoint": value for role, value in self.checkpoints.items()},
        }


def prepare_target_data(
    dataset: str,
    target: int,
    seed: int = 42,
    test_target_share: float | None = 0.4,
    device: torch.device | str | None = None,
    batch_size: int = 256,
    num_workers: int = 2,
) -> TargetData:
    config = get_dataset_config(dataset)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pool = build_pool(dataset)
    split = load_or_create_split(dataset, pool.targets, seed=seed)
    subsets = target_subsets(split, pool.targets, target, test_target_share=test_target_share)

    checkpoints: dict[str, str] = {}

    def feature_extractor(target_class: int | None):
        checkpoint = resolve_checkpoint(dataset, split.split_id, target_class)
        model = load_resnet18(config, checkpoint, device)
        role = "baseline" if target_class is None else "excluded"
        checkpoints[role] = f"{checkpoint.name}@{file_hash(checkpoint)}"
        print(f"{role}: {checkpoint} ({checkpoints[role]})")

        def features_for(indices: np.ndarray) -> FeatureSet:
            features, preds, labels = cached_features(
                model, checkpoint, pool, indices, device,
                batch_size=batch_size, num_workers=num_workers,
            )
            return FeatureSet(indices, features, preds, labels)

        return features_for

    excluded = feature_extractor(target)
    baseline = feature_extractor(None)
    return TargetData(
        dataset=dataset,
        target=target,
        split_id=split.split_id,
        test_target_share=test_target_share,
        class_names=config.class_names,
        negative=excluded(subsets.corrector_negative),
        positive=excluded(subsets.corrector_positive),
        test=excluded(subsets.test),
        baseline_test_preds=baseline(subsets.test).preds,
        checkpoints=checkpoints,
    )


def evaluate_corrector(
    corrector: ErrorCorrector,
    data: TargetData,
    fit: bool = True,
) -> tuple[dict[str, float], np.ndarray]:
    """Fit (optionally) and evaluate a corrector; returns (metrics, corrected predictions)."""
    metrics: dict[str, float] = {}
    if fit:
        start = time.perf_counter()
        corrector.fit(data.negative.features, data.positive.features)
        metrics["fit_time_sec"] = time.perf_counter() - start

    test = data.test
    start = time.perf_counter()
    scores = corrector.decision_function(test.features)
    metrics["predict_time_ms_per_1k"] = (time.perf_counter() - start) * 1e6 / len(scores)
    corrected = np.where(scores > 0, data.target, test.preds)

    is_target = test.labels == data.target
    metrics.update({f"sep_{k}": v for k, v in binary_metrics(is_target, scores).items()})
    train_scores = corrector.decision_function(
        np.vstack((data.negative.features, data.positive.features))
    )
    train_is_target = np.r_[
        np.zeros(len(data.negative.labels), bool), np.ones(len(data.positive.labels), bool)
    ]
    metrics["sep_train_auc"] = binary_metrics(train_is_target, train_scores)["auc"]

    new = classification_metrics(test.labels, corrected, data.all_labels)
    base = classification_metrics(test.labels, data.baseline_test_preds, data.all_labels)
    excluded = classification_metrics(test.labels, test.preds, data.old_labels)
    metrics.update({
        "f1_macro": new["f1_macro"],
        "accuracy": new["accuracy"],
        "baseline_f1_macro": base["f1_macro"],
        "baseline_accuracy": base["accuracy"],
        "power_macro": power(new["f1_macro"], base["f1_macro"]),
        "excluded_old_f1_macro": excluded["f1_macro"],
    })
    for label in data.all_labels:
        name = metric_key(f"{label}_{data.class_names[label]}")
        metrics[f"f1_class_{name}"] = new["f1_per_class"][label]
        metrics[f"baseline_f1_class_{name}"] = base["f1_per_class"][label]
        metrics[f"power_class_{name}"] = power(new["f1_per_class"][label], base["f1_per_class"][label])
    metrics.update(new_class_metrics(test.labels, test.preds, corrected, data.target, data.old_labels))

    projector = corrector.projector_
    metrics["n_components"] = projector.n_components_
    if hasattr(projector, "explained_variance_"):
        metrics["explained_variance"] = projector.explained_variance_
    return metrics, corrected


# Metrics logged to MLflow for every (architecture, separator); everything else is in results.csv.
KEY_METRICS = (
    "f1_macro", "power_macro",
    "target_recall", "target_precision", "target_f1",
    "old_damage_rate", "old_false_alarm_rate", "old_f1_macro_delta",
    "sep_auc", "sep_balanced_accuracy",
)
# Same for every corrector of a target: logged once per target run.
TARGET_METRICS = ("baseline_f1_macro", "baseline_accuracy", "excluded_old_f1_macro")


@dataclass
class GridPoint:
    """One corrector configuration of a sweep; `step` is the MLflow step of its metrics."""

    config: CorrectorConfig
    extra: dict = field(default_factory=dict)
    step: int = 0


def architecture_params(grid: list[GridPoint]) -> dict[str, str]:
    """`simple.whiten`, `full.dispatcher`, ...: how each architecture of the grid was configured.

    If the grid sweeps projections, projection settings vary per step and are
    in results.csv (`projection` column) instead.
    """
    single_projection = len({point.config.projection for point in grid}) == 1
    params: dict[str, str] = {}
    for point in grid:
        config = point.config
        if f"{config.architecture}.n_clusters" in params:
            continue
        described = config.describe(include_projection=single_projection)
        if not single_projection:
            described["projection"] = "перебор, см. колонку projection в results.csv"
        params.update({f"{config.architecture}.{key}": value for key, value in described.items()})
    params["grid.separators"] = ",".join(dict.fromkeys(point.config.separator for point in grid))
    return params


def architectures_markdown(grid: list[GridPoint]) -> str:
    """Side-by-side table of simple / full settings for the sweep run artifact."""
    params = architecture_params(grid)
    architectures = list(dict.fromkeys(point.config.architecture for point in grid))
    keys = list(dict.fromkeys(
        key.split(".", 1)[1] for key in params if "." in key and key.split(".", 1)[0] in architectures
    ))
    lines = [
        "# Настройки архитектур",
        "",
        f"Сепараторы: {params['grid.separators']}",
        "",
        "| параметр | " + " | ".join(architectures) + " |",
        "|---|" + "---|" * len(architectures),
    ]
    for key in keys:
        lines.append(f"| {key} | " + " | ".join(params.get(f"{a}.{key}", "") for a in architectures) + " |")
    lines += [
        "",
        "Отличия от исходных версий (подробно: docs/full_architecture_review.md):",
        "- MATLAB-ноутбук строил PCA только по CR, 200 компонент, без whitening, один общий порог "
        "для всех кластеров; здесь fit_on/whiten/n_components — параметры выше, порог свой у кластера.",
        "- Ваши simple-ноутбуки: PCA по Кайзеру с whitening по старым классам, порог = predict сепаратора.",
        "- «Ошибки» (positives) здесь — объекты нового класса; negatives — все старые классы (CR+WR).",
    ]
    return "\n".join(lines) + "\n"


def result_row(data: TargetData, point: GridPoint, corrector: ErrorCorrector, metrics: dict) -> dict:
    config = point.config
    return {
        "dataset": data.dataset,
        "target": data.target,
        "target_name": data.target_name,
        "architecture": config.architecture,
        "n_clusters": config.n_clusters,
        "separator": config.separator,
        "threshold": config.threshold,
        "projection": config.projection.label(),
        **point.extra,
        "cluster_sizes": ",".join(map(str, corrector.cluster_sizes_)),
        **metrics,
    }


def run_target(
    data: TargetData,
    grid: list[GridPoint],
    sweep: str,
    log_figures: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """One nested MLflow run per target (= per excluded model) with every corrector of the grid.

    Metrics are named ``<architecture>.<separator>.<metric>`` (only KEY_METRICS);
    the full table with all metrics goes to the ``results.csv`` artifact.
    """
    run_name = f"{data.dataset}_t{data.target}_{metric_key(data.target_name)}"
    tags = {"sweep": sweep, "level": "target", "dataset": data.dataset, "target": str(data.target)}
    rows = []
    with mlflow.start_run(run_name=run_name, tags=tags, nested=True):
        mlflow.log_params(data.as_params())
        mlflow.log_params(architecture_params(grid))
        projections = {point.config.projection.label() for point in grid}
        if len(projections) == 1:
            mlflow.log_params(grid[0].config.projection.as_params())

        for point in grid:
            config = point.config
            corrector = ErrorCorrector(config)
            metrics, corrected = evaluate_corrector(corrector, data)
            rows.append(result_row(data, point, corrector, metrics))
            prefix = f"{config.architecture}.{config.separator}"
            log_metrics({f"{prefix}.{name}": metrics[name] for name in KEY_METRICS}, step=point.step)
            if verbose:
                print(
                    f"[t={data.target} {config.architecture:6s} {config.separator:6s} {point.extra or ''}] "
                    f"f1={metrics['f1_macro']:.3f} P_c={metrics['power_macro']:.3f} "
                    f"auc={metrics['sep_auc']:.3f} target_recall={metrics['target_recall']:.3f} "
                    f"damage={metrics['old_damage_rate']:.3f}"
                )
            if log_figures:
                names = [f"{label}: {name}" for label, name in enumerate(data.class_names)]
                figure = confusion_matrix_figure(
                    data.test.labels, corrected, data.all_labels, names,
                    title=f"{config.architecture}/{config.separator}, new class {data.target} "
                          f"({data.target_name}), {config.projection.label()}",
                )
                suffix = f"_step{point.step}" if len(projections) > 1 else ""
                mlflow.log_figure(figure, f"confusion_matrices/{prefix.replace('.', '_')}{suffix}.png")
                plt.close(figure)

        log_metrics({name: rows[0][name] for name in TARGET_METRICS})
        frame = pd.DataFrame(rows)
        log_table(frame, "results.csv")
    return frame


def log_table(frame: pd.DataFrame, name: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / name
        frame.to_csv(path, index=False)
        mlflow.log_artifact(str(path))
