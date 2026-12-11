"""Where backbone checkpoints live.

Local layout: ``models/<split_id>/resnet18_<kind>.pth`` where kind is
``baseline`` or ``without<T>``. The same file is logged to MLflow
(experiment ``backbone_<dataset>``) with tags ``kind``, ``target`` and
``split_id``; if the local file is missing it is downloaded from the latest
finished run with matching tags. No run ids in code or notebooks.
"""
from pathlib import Path

import mlflow

from src.paths import MODELS_DIR


CHECKPOINT_ARTIFACT_DIR = "checkpoint"


def checkpoint_kind(target: int | None) -> str:
    return "baseline" if target is None else f"without{target}"


def backbone_experiment(dataset: str) -> str:
    return f"backbone_{dataset}"


def local_checkpoint_path(split_id: str, target: int | None) -> Path:
    return MODELS_DIR / split_id / f"resnet18_{checkpoint_kind(target)}.pth"


def resolve_checkpoint(dataset: str, split_id: str, target: int | None) -> Path:
    path = local_checkpoint_path(split_id, target)
    if path.exists():
        return path

    experiment = mlflow.get_experiment_by_name(backbone_experiment(dataset))
    if experiment is None:
        raise FileNotFoundError(
            f"Нет {path} и нет MLflow-эксперимента {backbone_experiment(dataset)!r}. "
            "Сначала обучите модель: scripts/train_backbone.py"
        )
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.kind = '{checkpoint_kind(target)}' and tags.split_id = '{split_id}' "
            "and attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise FileNotFoundError(
            f"Нет {path} и нет завершённого run с kind={checkpoint_kind(target)}, split_id={split_id}"
        )
    run_id = runs.iloc[0]["run_id"]
    path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=f"{CHECKPOINT_ARTIFACT_DIR}/{path.name}",
        dst_path=str(path.parent),
    )
    Path(downloaded).replace(path)
    if not any(Path(downloaded).parent.iterdir()):
        Path(downloaded).parent.rmdir()
    return path
