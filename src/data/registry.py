from dataclasses import dataclass

from torchvision import transforms


@dataclass(frozen=True)
class DatasetConfig:
    """Static description of a dataset used in the experiments."""

    name: str
    num_classes: int
    class_names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    input_channels: int = 3
    image_size: tuple[int, int] | None = None
    # Small 32x32 images: ResNet18 gets a CIFAR stem (see docs/cifar_resnet_stem.md).
    small_input: bool = False
    # Sub-directory inside DATA_DIR for ImageFolder datasets.
    subdir: str | None = None


DATASET_REGISTRY: dict[str, DatasetConfig] = {
    "cifar10": DatasetConfig(
        name="cifar10",
        num_classes=10,
        class_names=(
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ),
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        small_input=True,
    ),
    "imagenette": DatasetConfig(
        name="imagenette",
        num_classes=10,
        class_names=(
            "tench", "English springer", "cassette player", "chain saw", "church",
            "French horn", "garbage truck", "gas pump", "golf ball", "parachute",
        ),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        image_size=(224, 224),
        subdir="imagenette2-320",
    ),
}


def get_dataset_config(name: str) -> DatasetConfig:
    try:
        return DATASET_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Неизвестный датасет {name!r}. Доступны: {available}") from error


def build_transform(config: DatasetConfig, augment: bool = False) -> transforms.Compose:
    """Deterministic eval transform; `augment` adds flips/crops for training."""
    steps = []
    if config.image_size is not None:
        steps.append(transforms.Resize(config.image_size))
    if augment:
        if config.small_input:
            steps.append(transforms.RandomCrop(32, padding=4))
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(config.mean, config.std),
    ])
    return transforms.Compose(steps)
