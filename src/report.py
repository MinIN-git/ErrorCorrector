"""Summary tables of a sweep: built from the results.csv of its target runs."""
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

SEPARATOR_ORDER = ["fisher", "lda", "svm", "logreg", "rf", "xgb", "knn"]
# Columns that identify one corrector configuration (besides target).
CONFIG_COLUMNS = ["architecture", "n_clusters", "separator", "threshold", "projection"]
SWEEP_PARAMS = ["tail_variance", "variance_min", "variance_max"]


def latest_sweep(experiment: str) -> str:
    runs = mlflow.search_runs(
        experiment_names=[experiment], filter_string="tags.level = 'target'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"В эксперименте {experiment!r} нет run'ов корректоров")
    return runs.iloc[0]["tags.sweep"]


def load_sweep_results(experiment: str, sweep: str) -> pd.DataFrame:
    """Concatenate results.csv of every target run of the sweep (also of resumed runs)."""
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.sweep = '{sweep}' and tags.level = 'target'",
        order_by=["attributes.start_time ASC"],
    )
    if runs.empty:
        raise SystemExit(f"Нет run'ов с sweep={sweep!r} в {experiment!r}")
    frames = []
    with tempfile.TemporaryDirectory() as directory:
        for run_id in runs["run_id"]:
            try:
                path = mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path="results.csv", dst_path=f"{directory}/{run_id}"
                )
            except Exception:  # the run crashed before writing its table
                continue
            frames.append(pd.read_csv(path))
    frame = pd.concat(frames, ignore_index=True)
    key = ["target", *CONFIG_COLUMNS, *[c for c in SWEEP_PARAMS if c in frame]]
    return frame.drop_duplicates(subset=key, keep="last").reset_index(drop=True)


def metric_table(frame: pd.DataFrame, metric: str) -> str:
    """Markdown table: rows = new class, columns = separators, last row = mean."""
    pivot = frame.pivot_table(index=["target", "target_name"], columns="separator", values=metric)
    columns = [name for name in SEPARATOR_ORDER if name in pivot.columns]
    columns += [name for name in pivot.columns if name not in columns]
    rows = [(name, pivot.loc[(target, name), columns]) for target, name in pivot.index]
    rows.append(("**Среднее**", pivot[columns].mean()))
    lines = [
        "| Новый класс | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, values in rows:
        lines.append(f"| {name} | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    return "\n".join(lines)


def group_columns(frame: pd.DataFrame, average_over: str | None = None) -> list[str]:
    columns = ["architecture", "projection", "threshold"]
    columns += [c for c in ("tail_variance",) if c in frame and c != average_over]
    return [c for c in columns if frame[c].nunique() > 1] or ["architecture"]


def build_report(
    frame: pd.DataFrame,
    metrics: list[str],
    title: str,
    average_over: str | None = None,
) -> str:
    lines = [f"# {title}", ""]
    common = {c: frame[c].iloc[0] for c in ("projection", "threshold") if frame[c].nunique() == 1}
    if common:
        lines += [", ".join(f"{k}: `{v}`" for k, v in common.items()), ""]
    columns = group_columns(frame, average_over)
    for keys, group in frame.groupby(columns):
        keys = keys if isinstance(keys, tuple) else (keys,)
        header = ", ".join(f"{name}={value}" for name, value in zip(columns, keys))
        for metric in metrics:
            lines += [f"## {metric} ({header})", "", metric_table(group, metric), ""]
    return "\n".join(lines)


def summary_metrics(frame: pd.DataFrame, metrics: tuple[str, ...]) -> dict[str, float]:
    """Mean over targets as `<architecture>.<separator>.<metric>`, if the sweep has one projection."""
    if frame["projection"].nunique() > 1 or frame["threshold"].nunique() > 1:
        return {}
    means = frame.groupby(["architecture", "separator"])[list(metrics)].mean()
    return {
        f"{architecture}.{separator}.{metric}": value
        for (architecture, separator), row in means.iterrows()
        for metric, value in row.items()
    }


def write(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
