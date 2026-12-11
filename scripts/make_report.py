"""Markdown tables (and optional plots) for a sweep of scripts/run_experiments.py.

    python -m scripts.make_report --dataset cifar10                       # latest sweep
    python -m scripts.make_report --sweep 20261001-1200 --metrics f1_macro power_macro target_recall
    python -m scripts.make_report --plot tail_variance                    # sweeps over the PCA tail

Data: results.csv of every target run of the sweep (resumed sweeps are merged).
The table is also saved as results.csv next to report.md for pandas / Excel.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.paths import OUTPUT_DIR, ensure_dir
from src.plots import metric_vs_param_figure
from src.report import build_report, latest_sweep, load_sweep_results, write
from src.tracking import metric_key, setup_mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--sweep", default=None, help="По умолчанию последний")
    parser.add_argument("--metrics", nargs="+", default=["f1_macro", "power_macro"])
    parser.add_argument("--plot", default=None, help="Параметр по оси X, например tail_variance")
    parser.add_argument("--output", type=Path, default=None, help="Куда записать markdown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = args.experiment or f"correctors_{args.dataset}"
    setup_mlflow(experiment)
    sweep = args.sweep or latest_sweep(experiment)
    frame = load_sweep_results(experiment, sweep)

    report = build_report(frame, args.metrics, title=f"{experiment}, sweep {sweep}", average_over=args.plot)
    print(report)
    out_dir = ensure_dir(OUTPUT_DIR / "reports" / experiment / sweep)
    write(report, args.output or out_dir / "report.md")
    frame.to_csv(out_dir / "results.csv", index=False)

    if args.plot:
        for (target, architecture), group in frame.groupby(["target_name", "architecture"]):
            for metric in args.metrics:
                figure = metric_vs_param_figure(
                    group, x=args.plot, y=metric, hue="separator",
                    title=f"{metric} vs {args.plot}: new class {target}, {architecture}",
                )
                name = metric_key(f"{metric}_vs_{args.plot}_{target}_{architecture}")
                figure.savefig(out_dir / f"{name}.png", bbox_inches="tight")
                plt.close(figure)
    print(f"Отчёт, results.csv и графики: {out_dir}")


if __name__ == "__main__":
    main()
