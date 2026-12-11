import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import classification_metrics


# How the saved epoch is chosen: metric in the epoch record and whether larger is better.
# Add an entry here to get a new rule (and --select-by in scripts/train_backbone.py).
SELECTION_RULES: dict[str, tuple[str, bool]] = {
    "val_f1_macro": ("val_f1_macro", True),
    "val_accuracy": ("val_accuracy", True),
    "val_loss": ("val_loss", False),
    "last": ("epoch", True),
}


@dataclass(frozen=True)
class TrainConfig:
    max_epochs: int = 15
    learning_rate: float = 1e-3
    batch_size: int = 64
    num_workers: int = 2
    augment: bool = False
    # Which epoch is saved (see SELECTION_RULES); computed on backbone_val only.
    select_by: str = "val_f1_macro"
    # Stop if `select_by` has not improved for this many epochs (None = never).
    patience: int | None = None
    # Only for smoke tests: stop an epoch after this many batches.
    max_batches_per_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.select_by not in SELECTION_RULES:
            raise ValueError(f"select_by: допустимы {list(SELECTION_RULES)}")


@dataclass
class TrainResult:
    best_epoch: int  # 1-based
    best_state: dict = field(repr=False)
    history: list[dict[str, float]]
    # "max_epochs" - all epochs were run; "early_stop" - `patience` epochs without improvement.
    stop_reason: str = "max_epochs"

    @property
    def epochs_trained(self) -> int:
        return len(self.history)


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (labels, predictions, mean cross-entropy loss)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    labels, preds, total_loss = [], [], 0.0
    with torch.inference_mode():
        for batch, (images, targets) in enumerate(loader):
            if max_batches is not None and batch >= max_batches:
                break
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, targets).item()
            preds.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(targets.cpu().numpy())
    labels, preds = np.concatenate(labels), np.concatenate(preds)
    return labels, preds, total_loss / max(len(labels), 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    eval_labels: Sequence[int],
    device: torch.device | str,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
) -> TrainResult:
    """Adam training for up to `config.max_epochs` epochs.

    After every epoch the model is evaluated on the validation loader and the
    state of the best epoch according to `config.select_by` is kept; the
    returned model holds that state. `eval_labels` must not contain an excluded
    class, otherwise its F1=0 caps macro-F1 at (n-1)/n.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    key, larger_is_better = SELECTION_RULES[config.select_by]
    history: list[dict[str, float]] = []
    best_value, best_epoch, best_state = None, 0, None

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss, n_batches = 0.0, 0
        for batch, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            if config.max_batches_per_epoch is not None and batch >= config.max_batches_per_epoch:
                break
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1

        labels, preds, val_loss = predict(
            model, val_loader, device, max_batches=config.max_batches_per_epoch
        )
        val = classification_metrics(labels, preds, eval_labels)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(n_batches, 1),
            "val_loss": val_loss,
            "val_accuracy": val["accuracy"],
            "val_f1_macro": val["f1_macro"],
        }
        history.append(record)

        value = record[key]
        improved = best_value is None or (value > best_value if larger_is_better else value < best_value)
        if improved:
            best_value, best_epoch = value, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch}/{config.max_epochs}: train_loss={record['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_f1_macro={val['f1_macro']:.4f}"
            + ("  <- best" if improved else "")
        )
        if on_epoch_end is not None:
            on_epoch_end(epoch, record)
        if config.patience is not None and epoch - best_epoch >= config.patience:
            print(f"Early stop: {config.select_by} не улучшался {config.patience} эпох")
            stop_reason = "early_stop"
            break
    else:
        stop_reason = "max_epochs"

    model.load_state_dict(best_state)
    return TrainResult(best_epoch=best_epoch, best_state=best_state, history=history, stop_reason=stop_reason)
