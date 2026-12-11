"""One deterministic, target-independent split of the dataset pool.

Parts (fractions are per class, so every part is stratified):

* ``backbone_train`` - training of every ResNet (baseline: all classes,
  excluded model: all classes except the target);
* ``backbone_val``   - choosing the best epoch;
* ``corrector_fit``  - "old class" (negative) samples for fitting a corrector;
  no ResNet has seen them;
* ``test``           - final evaluation of correctors *and* the baseline;
  no ResNet has seen them.

The split is saved to ``splits/<dataset>_seed<seed>.json`` and reused, so the
baseline and all excluded models are trained on exactly the same images and
none of them sees the test part.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.paths import SPLITS_DIR


PARTS = ("backbone_train", "backbone_val", "corrector_fit", "test")
DEFAULT_FRACTIONS = {
    "backbone_train": 0.70,
    "backbone_val": 0.10,
    "corrector_fit": 0.10,
    "test": 0.10,
}


@dataclass(frozen=True)
class DatasetSplit:
    dataset: str
    seed: int
    fractions: dict[str, float]
    targets_hash: str
    parts: dict[str, np.ndarray] = field(repr=False)

    @property
    def split_id(self) -> str:
        return f"{self.dataset}_seed{self.seed}"

    def indices(self, *names: str) -> np.ndarray:
        return np.concatenate([self.parts[name] for name in names])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset,
            "seed": self.seed,
            "fractions": self.fractions,
            "targets_hash": self.targets_hash,
            "parts": {name: self.parts[name].tolist() for name in PARTS},
        }
        path.write_text(json.dumps(payload))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DatasetSplit":
        payload = json.loads(Path(path).read_text())
        return cls(
            dataset=payload["dataset"],
            seed=payload["seed"],
            fractions=payload["fractions"],
            targets_hash=payload["targets_hash"],
            parts={name: np.asarray(payload["parts"][name], dtype=int) for name in PARTS},
        )


def make_split(
    dataset: str,
    targets: np.ndarray,
    seed: int = 42,
    fractions: dict[str, float] | None = None,
) -> DatasetSplit:
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    if set(fractions) != set(PARTS):
        raise ValueError(f"fractions должны содержать ровно части {PARTS}")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Сумма fractions должна быть равна 1")

    targets = np.asarray(targets, dtype=int)
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {name: [] for name in PARTS}
    cumulative = np.cumsum([fractions[name] for name in PARTS])

    for label in np.unique(targets):
        class_indices = rng.permutation(np.flatnonzero(targets == label))
        bounds = np.round(cumulative * len(class_indices)).astype(int)
        for name, chunk in zip(PARTS, np.split(class_indices, bounds[:-1])):
            parts[name].append(chunk)

    return DatasetSplit(
        dataset=dataset,
        seed=seed,
        fractions=fractions,
        targets_hash=_targets_hash(targets),
        parts={name: np.sort(np.concatenate(chunks)) for name, chunks in parts.items()},
    )


def load_or_create_split(
    dataset: str,
    targets: np.ndarray,
    seed: int = 42,
    fractions: dict[str, float] | None = None,
    directory: str | Path = SPLITS_DIR,
) -> DatasetSplit:
    """Load ``splits/<dataset>_seed<seed>.json`` or create it on first use."""
    path = Path(directory) / f"{dataset}_seed{seed}.json"
    if not path.exists():
        split = make_split(dataset, targets, seed=seed, fractions=fractions)
        split.save(path)
        return split

    split = DatasetSplit.load(path)
    if split.targets_hash != _targets_hash(np.asarray(targets, dtype=int)):
        raise ValueError(
            f"{path} построен для другого набора картинок (не совпадает hash меток). "
            "Удалите файл, только если вы осознанно меняете сплит: старые модели станут невалидны."
        )
    if fractions is not None and split.fractions != dict(fractions):
        raise ValueError(f"{path} сохранён с fractions={split.fractions}, запрошено {fractions}")
    return split


@dataclass(frozen=True)
class TargetSubsets:
    """Pool indices for one "new class" experiment."""

    target: int
    backbone_train: np.ndarray      # without the target class
    backbone_val: np.ndarray        # without the target class
    corrector_negative: np.ndarray  # old classes, unseen by the excluded model
    corrector_positive: np.ndarray  # target class outside the test part
    test: np.ndarray                # target + (sub-sampled) old classes from the test part


def target_subsets(
    split: DatasetSplit,
    targets: np.ndarray,
    target: int,
    test_target_share: float | None = 0.4,
    seed: int | None = None,
) -> TargetSubsets:
    """Build all subsets for one target class.

    ``test_target_share`` keeps the previous evaluation protocol where the new
    class is ~40 % of the test set: all target images of the test part are used
    and old classes are randomly sub-sampled to reach the share. ``None`` keeps
    the natural class proportions.
    """
    targets = np.asarray(targets, dtype=int)

    def without_target(indices: np.ndarray) -> np.ndarray:
        return indices[targets[indices] != target]

    def only_target(indices: np.ndarray) -> np.ndarray:
        return indices[targets[indices] == target]

    test_target = only_target(split.parts["test"])
    test_old = without_target(split.parts["test"])
    if test_target_share is not None:
        if not 0 < test_target_share < 1:
            raise ValueError("test_target_share должен быть в (0, 1) или None")
        n_old = int(round(len(test_target) * (1 - test_target_share) / test_target_share))
        if n_old > len(test_old):
            warnings.warn(
                f"Для доли target={test_target_share} нужно {n_old} старых объектов, "
                f"в test есть только {len(test_old)}; берём все."
            )
            n_old = len(test_old)
        rng = np.random.default_rng(split.seed + target if seed is None else seed)
        test_old = np.sort(rng.choice(test_old, size=n_old, replace=False))

    return TargetSubsets(
        target=target,
        backbone_train=without_target(split.parts["backbone_train"]),
        backbone_val=without_target(split.parts["backbone_val"]),
        corrector_negative=without_target(split.parts["corrector_fit"]),
        corrector_positive=only_target(
            split.indices("backbone_train", "backbone_val", "corrector_fit")
        ),
        test=np.sort(np.concatenate([test_old, test_target])),
    )


def _targets_hash(targets: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(targets, dtype=np.int64).tobytes()).hexdigest()[:16]
