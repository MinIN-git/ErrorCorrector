import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.pool import pool_subset
from src.paths import FEATURES_CACHE_DIR


def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Penultimate-layer (avgpool) features, predictions and labels in one pass."""
    model.eval().to(device)
    features, preds, labels = [], [], []
    captured: dict[str, torch.Tensor] = {}
    hook = model.avgpool.register_forward_hook(
        lambda _module, _inputs, output: captured.__setitem__("x", output.flatten(1))
    )
    try:
        with torch.inference_mode():
            for images, targets in loader:
                logits = model(images.to(device, non_blocking=True))
                features.append(captured.pop("x").cpu().numpy())
                preds.append(logits.argmax(dim=1).cpu().numpy())
                labels.append(targets.numpy())
    finally:
        hook.remove()
    return np.vstack(features), np.concatenate(preds), np.concatenate(labels)


def cached_features(
    model: nn.Module,
    checkpoint: str | Path,
    pool: Dataset,
    indices: np.ndarray,
    device: torch.device | str,
    batch_size: int = 256,
    num_workers: int = 2,
    cache_dir: str | Path = FEATURES_CACHE_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`extract_features` for pool `indices`, cached by (checkpoint content, indices)."""
    indices = np.asarray(indices, dtype=int)
    key = f"{file_hash(checkpoint)}_{_array_hash(indices)}"
    path = Path(cache_dir) / Path(checkpoint).stem / f"{key}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["features"], cached["preds"], cached["labels"]

    loader = DataLoader(
        pool_subset(pool, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    features, preds, labels = extract_features(model, loader, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features, preds=preds, labels=labels)
    return features, preds, labels


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha1()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _array_hash(array: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(array, dtype=np.int64).tobytes()).hexdigest()[:12]
