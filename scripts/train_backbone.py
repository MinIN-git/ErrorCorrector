"""Train ResNet18 backbones on the shared split.

    python -m scripts.train_backbone --dataset cifar10 --baseline
    python -m scripts.train_backbone --dataset cifar10 --target 9
    python -m scripts.train_backbone --dataset cifar10 --all      # baseline + every target
    python -m scripts.train_backbone --dataset cifar10 --all --max-epochs 40 --patience 5 --select-by val_loss

Checkpoints go to models/<split_id>/ and to MLflow (experiment backbone_<dataset>).
"""
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import build_pool, get_dataset_config, load_or_create_split, pool_subset, target_subsets
from src.features import file_hash
from src.metrics import classification_metrics
from src.models import TrainConfig, build_resnet18, checkpoint_kind, local_checkpoint_path, predict, train_model
from src.models.checkpoints import CHECKPOINT_ARTIFACT_DIR, backbone_experiment
from src.models.trainer import SELECTION_RULES
from src.plots import confusion_matrix_figure, training_curves_figure
from src.tracking import log_metrics, metric_key, setup_mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="cifar10")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--target", type=int, nargs="+", help="Исключаемые классы (по одной модели на каждый)")
    which.add_argument("--baseline", action="store_true", help="Модель на всех классах")
    which.add_argument("--all", action="store_true", help="Baseline и модели без каждого класса")
    parser.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=15,
                        help="Верхняя граница; сохраняется лучшая эпоха по --select-by")
    parser.add_argument("--select-by", default="val_f1_macro", choices=list(SELECTION_RULES),
                        help="Как выбирать сохраняемую эпоху (по backbone_val)")
    parser.add_argument("--patience", type=int, default=None,
                        help="Ранняя остановка: N эпох без улучшения --select-by")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--augment", action="store_true", help="Флипы/кропы при обучении")
    parser.add_argument("--seed", type=int, default=42, help="Seed сплита и обучения")
    parser.add_argument("--max-batches", type=int, default=None, help="Только для отладки")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(args: argparse.Namespace, target: int | None) -> Path:
    config = get_dataset_config(args.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    train_pool = build_pool(args.dataset, augment=args.augment)
    eval_pool = build_pool(args.dataset)
    split = load_or_create_split(args.dataset, eval_pool.targets, seed=args.seed)
    if target is None:
        train_idx, val_idx = split.parts["backbone_train"], split.parts["backbone_val"]
        test_idx = split.parts["test"]
        labels = list(range(config.num_classes))
    else:
        subsets = target_subsets(split, eval_pool.targets, target, test_target_share=None)
        train_idx, val_idx = subsets.backbone_train, subsets.backbone_val
        test_idx = split.parts["test"][eval_pool.targets[split.parts["test"]] != target]
        labels = [label for label in range(config.num_classes) if label != target]

    train_config = TrainConfig(
        max_epochs=args.max_epochs, learning_rate=args.lr, batch_size=args.batch_size,
        num_workers=args.num_workers, augment=args.augment, select_by=args.select_by,
        patience=args.patience, max_batches_per_epoch=args.max_batches,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = lambda pool, idx, shuffle: DataLoader(  # noqa: E731
        pool_subset(pool, idx), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, generator=generator if shuffle else None,
    )

    kind = checkpoint_kind(target)
    with mlflow.start_run(
        run_name=f"{args.dataset}_{kind}",
        tags={"kind": kind, "target": "" if target is None else str(target), "split_id": split.split_id},
    ):
        mlflow.log_params({
            **{key: value for key, value in vars(train_config).items()},
            "dataset": args.dataset, "kind": kind, "target": target, "seed": args.seed,
            "split_id": split.split_id, "small_input_stem": config.small_input,
            "train_size": len(train_idx), "val_size": len(val_idx), "test_size": len(test_idx),
            "eval_labels": ",".join(map(str, labels)),
        })
        model = build_resnet18(config)
        result = train_model(
            model, loader(train_pool, train_idx, True), loader(eval_pool, val_idx, False),
            train_config, labels, device,
            on_epoch_end=lambda epoch, record: log_metrics(record, step=epoch),  # curves in MLflow
        )
        log_metrics({"best_epoch": result.best_epoch, "epochs_trained": result.epochs_trained})
        mlflow.set_tags({
            "best_epoch": str(result.best_epoch),
            "select_by": train_config.select_by,
            "stop_reason": result.stop_reason,
        })
        figure = training_curves_figure(
            result.history, train_config.select_by, result.best_epoch, result.stop_reason,
            title=f"{args.dataset} {kind}",
        )
        mlflow.log_figure(figure, "training_curves.png")
        plt.close(figure)

        y_true, y_pred, test_loss = predict(model, loader(eval_pool, test_idx, False), device)
        test = classification_metrics(y_true, y_pred, labels)
        log_metrics({"test_loss": test_loss, "test_accuracy": test["accuracy"], "test_f1_macro": test["f1_macro"]})
        log_metrics({
            f"test_f1_class_{metric_key(f'{label}_{config.class_names[label]}')}": value
            for label, value in test["f1_per_class"].items()
        })
        names = [f"{label}: {config.class_names[label]}" for label in labels]
        figure = confusion_matrix_figure(y_true, y_pred, labels, names, normalize="true", title=f"{kind}, test")
        mlflow.log_figure(figure, "confusion_matrix_test.png")
        plt.close(figure)

        path = local_checkpoint_path(split.split_id, target)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.best_state, path)
        mlflow.log_artifact(str(path), CHECKPOINT_ARTIFACT_DIR)
        mlflow.set_tag("checkpoint_sha", file_hash(path))
        print(
            f"Saved {path} (best epoch {result.best_epoch} of {result.epochs_trained}, "
            f"test f1_macro={test['f1_macro']:.4f})"
        )
    return path


def main() -> None:
    args = parse_args()
    setup_mlflow(backbone_experiment(args.dataset))
    if args.baseline:
        targets = [None]
    elif args.all:
        targets = [None, *range(get_dataset_config(args.dataset).num_classes)]
    else:
        targets = args.target
    for target in targets:
        train_one(args, target)


if __name__ == "__main__":
    main()
