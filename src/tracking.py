import math

import mlflow
from dotenv import load_dotenv

from src.paths import PROJECT_ROOT


def setup_mlflow(experiment: str) -> None:
    """Read MLFLOW_* from .env (already-set env vars win) and select the experiment."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    mlflow.set_experiment(experiment)


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log numeric metrics, skipping NaN (e.g. P_c when the baseline F1 is 0)."""
    clean = {
        key: float(value) for key, value in metrics.items()
        if value is not None and not (isinstance(value, float) and math.isnan(value))
    }
    mlflow.log_metrics(clean, step=step)


def metric_key(name: str) -> str:
    """MLflow-safe metric name (class names may contain spaces)."""
    return "".join(ch if ch.isalnum() or ch in "_-./" else "_" for ch in name)
