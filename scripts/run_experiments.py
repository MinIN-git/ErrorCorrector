"""Grid of corrector experiments.

MLflow layout (experiment correctors_<dataset>):

    sweep run "<sweep>"                 results.csv + report.md for all targets,
    |                                   mean metrics <architecture>.<separator>.<metric>
    +-- target run "cifar10_t9_truck"   one per excluded model: metrics of every corrector
                                        <architecture>.<separator>.<metric>, results.csv,
                                        confusion_matrices/

Examples (all of them also accept --n-clusters 1 10 to compare the
simplified and the full architecture in one go):

    # many_separability_methods: PCA (Kaiser, whitening) + all separators
    python -m scripts.run_experiments --dataset cifar10

    # many_separability_methods_no_dim_reduction
    python -m scripts.run_experiments --dataset cifar10 --projection none

    # feature_residual: only the PCA "tail" 0.60-0.99
    python -m scripts.run_experiments --n-components 100 --variance-range 0.60 0.99

    # plot_res: sweep the lower bound of the tail
    python -m scripts.run_experiments --n-components 100 --variance-range-sweep 0.98:0.20:-0.02
"""
import argparse
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd

from src.corrector import SEPARATORS, CorrectorConfig, ProjectionConfig
from src.data import get_dataset_config
from src.experiment import (
    KEY_METRICS, GridPoint, architecture_params, architectures_markdown, log_table, prepare_target_data, run_target,
)
from src.report import build_report, summary_metrics
from src.tracking import log_metrics, setup_mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--targets", type=int, nargs="+", default=None, help="По умолчанию все классы")
    parser.add_argument("--separators", nargs="+", default=list(SEPARATORS), choices=list(SEPARATORS))
    parser.add_argument("--n-clusters", type=int, nargs="+", default=[1, 10],
                        help="1 = упрощённый корректор, >1 = полный")
    parser.add_argument("--threshold", default="native", choices=["native", "balanced"])

    projection = parser.add_argument_group("projection")
    projection.add_argument("--projection", default="pca", choices=["pca", "none"])
    projection.add_argument("--n-components", default="kaiser", help="int | kaiser | all")
    projection.add_argument("--no-whiten", dest="whiten", action="store_false")
    projection.add_argument("--fit-on", default="negative", choices=["negative", "positive", "all"])
    tail = projection.add_mutually_exclusive_group()
    tail.add_argument("--variance-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    tail.add_argument("--variance-range-sweep", metavar="START:STOP:STEP",
                      help="Перебор нижней границы хвоста, верхняя = --variance-max")
    projection.add_argument("--variance-max", type=float, default=0.99)

    parser.add_argument("--test-target-share", default="0.4", help="Доля target в test или 'natural'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment", default=None, help="По умолчанию correctors_<dataset>")
    parser.add_argument("--sweep", default=None, help="Тег для группировки run'ов; по умолчанию время запуска")
    parser.add_argument("--no-figures", dest="figures", action="store_false")
    return parser.parse_args()


def projection_grid(args: argparse.Namespace) -> list[tuple[ProjectionConfig, dict, int]]:
    """(projection, extra params, MLflow step). In a tail sweep step = 100 * variance_min."""
    n_components = {"kaiser": "kaiser", "all": None}.get(args.n_components)
    if n_components is None and args.n_components != "all":
        n_components = int(args.n_components)

    def make(variance_range):
        config = ProjectionConfig(
            method=args.projection, n_components=n_components, whiten=args.whiten,
            variance_range=variance_range, fit_on=args.fit_on,
        )
        extra = {}
        if variance_range is not None:
            low, high = variance_range
            extra = {"variance_min": low, "variance_max": high, "tail_variance": round(high - low, 4)}
        return config, extra, int(round(variance_range[0] * 100)) if variance_range else 0

    if args.variance_range_sweep:
        start, stop, step = map(float, args.variance_range_sweep.split(":"))
        lows = np.round(np.arange(start, stop + step / 2, step), 4)
        return [make((float(low), args.variance_max)) for low in lows if low < args.variance_max]
    return [make(tuple(args.variance_range) if args.variance_range else None)]


def main() -> None:
    args = parse_args()
    dataset = get_dataset_config(args.dataset)
    targets = args.targets if args.targets is not None else list(range(dataset.num_classes))
    share = None if args.test_target_share == "natural" else float(args.test_target_share)
    sweep = args.sweep or datetime.now().strftime("%Y%m%d-%H%M%S")
    setup_mlflow(args.experiment or f"correctors_{args.dataset}")
    grid = [
        GridPoint(
            CorrectorConfig(
                separator=separator, n_clusters=n_clusters, projection=projection,
                threshold=args.threshold, random_state=args.seed,
            ),
            extra,
            step,
        )
        for projection, extra, step in projection_grid(args)
        for n_clusters in args.n_clusters
        for separator in args.separators
    ]
    print(f"sweep={sweep}: {len(targets)} targets x {len(grid)} correctors")

    frames = []
    with mlflow.start_run(run_name=sweep, tags={"sweep": sweep, "level": "sweep", "dataset": args.dataset}):
        mlflow.log_params({key: str(value) for key, value in vars(args).items()})
        mlflow.log_params(architecture_params(grid))
        mlflow.log_text(architectures_markdown(grid), "architectures.md")
        for target in targets:
            data = prepare_target_data(args.dataset, target, seed=args.seed, test_target_share=share)
            frames.append(run_target(data, grid, sweep, log_figures=args.figures))

        results = pd.concat(frames, ignore_index=True)
        log_table(results, "results.csv")
        average_over = "tail_variance" if args.variance_range_sweep else None
        report = build_report(
            results, ["f1_macro", "power_macro", "target_recall", "old_damage_rate"],
            title=f"{args.dataset}, sweep {sweep}", average_over=average_over,
        )
        mlflow.log_text(report, "report.md")
        log_metrics(summary_metrics(results, KEY_METRICS))
    print(report)


if __name__ == "__main__":
    main()
