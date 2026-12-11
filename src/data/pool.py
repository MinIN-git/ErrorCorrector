"""The "pool" is every labelled image of a dataset, regardless of the official split.

All experiment subsets are index lists into the pool (see `splits.py`), so every
model and every corrector draws its data from one place.
"""
from pathlib import Path

import numpy as np
from torch.utils.data import ConcatDataset, Dataset, Subset
from torchvision import datasets

from src.data.registry import DatasetConfig, build_transform, get_dataset_config
from src.paths import DATA_DIR


class Pool(Dataset):
    """Concatenation of all official splits with a flat `targets` array."""

    def __init__(self, parts: list[Dataset], targets: np.ndarray):
        self._dataset = ConcatDataset(parts)
        self.targets = targets

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index):
        return self._dataset[index]


def build_pool(
    name: str,
    root: str | Path = DATA_DIR,
    augment: bool = False,
    download: bool = True,
) -> Pool:
    config = get_dataset_config(name)
    transform = build_transform(config, augment=augment)
    root = Path(root)

    if name == "cifar10":
        parts = [
            datasets.CIFAR10(root=root, train=train, transform=transform, download=download)
            for train in (True, False)
        ]
    elif config.subdir is not None:
        base = _imagefolder_root(config, root)
        parts = [
            datasets.ImageFolder(base / split, transform=transform)
            for split in ("train", "val")
        ]
    else:
        raise ValueError(f"Не знаю, как собрать пул для датасета {name!r}")

    targets = np.concatenate([np.asarray(part.targets, dtype=int) for part in parts])
    return Pool(parts, targets)


def pool_subset(pool: Pool, indices: np.ndarray) -> Subset:
    return Subset(pool, np.asarray(indices, dtype=int).tolist())


def _imagefolder_root(config: DatasetConfig, root: Path) -> Path:
    if (root / "train").is_dir() and (root / "val").is_dir():
        return root
    return root / config.subdir
