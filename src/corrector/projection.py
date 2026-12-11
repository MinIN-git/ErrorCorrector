from dataclasses import asdict, dataclass

import numpy as np
from sklearn.decomposition import PCA


FIT_ON = ("negative", "positive", "all")


@dataclass(frozen=True)
class ProjectionConfig:
    """Feature space in which the dispatcher and separators work.

    * ``method="none"``  - centring (+ per-feature scaling if ``whiten``);
    * ``method="pca"``   - PCA with ``n_components`` = int | "kaiser" | None (all);
    * ``variance_range`` - keep only components whose cumulative explained
      variance lies in [min, max] (the "tail" experiments);
    * ``fit_on``         - which samples define the space: old classes
      ("negative", as in the simple notebooks and MATLAB setPC=2), the new
      class ("positive") or both ("all").
    """

    method: str = "pca"
    n_components: int | str | None = "kaiser"
    whiten: bool = True
    variance_range: tuple[float, float] | None = None
    fit_on: str = "negative"

    def __post_init__(self) -> None:
        if self.method not in ("pca", "none"):
            raise ValueError("method: допустимы 'pca' и 'none'")
        if self.fit_on not in FIT_ON:
            raise ValueError(f"fit_on: допустимы {FIT_ON}")
        if isinstance(self.n_components, str) and self.n_components != "kaiser":
            raise ValueError("n_components: int, 'kaiser' или None")
        if self.variance_range is not None:
            low, high = self.variance_range
            if not 0 <= low < high <= 1:
                raise ValueError("variance_range должен быть 0 <= min < max <= 1")
            if self.method != "pca":
                raise ValueError("variance_range имеет смысл только для method='pca'")

    def label(self) -> str:
        """Short human-readable name, e.g. 'pca/kaiser/whiten/fit=negative'."""
        parts = [self.method]
        if self.method == "pca":
            parts.append(str(self.n_components if self.n_components is not None else "all"))
        if self.whiten:
            parts.append("whiten")
        if self.variance_range is not None:
            parts.append(f"tail={self.variance_range[0]}-{self.variance_range[1]}")
        parts.append(f"fit={self.fit_on}")
        return "/".join(parts)

    def as_params(self) -> dict:
        params = {f"projection_{key}": value for key, value in asdict(self).items()}
        if self.variance_range is not None:
            params["projection_variance_range"] = f"{self.variance_range[0]}-{self.variance_range[1]}"
        return params


class Projector:
    def __init__(self, config: ProjectionConfig | None = None):
        self.config = config or ProjectionConfig()

    def fit(self, negatives: np.ndarray, positives: np.ndarray) -> "Projector":
        reference = {
            "negative": negatives,
            "positive": positives,
            "all": np.vstack((negatives, positives)),
        }[self.config.fit_on]
        self.mean_ = reference.mean(axis=0)

        if self.config.method == "none":
            self.pca_ = None
            self.scale_ = reference.std(axis=0) if self.config.whiten else np.ones(reference.shape[1])
            self.scale_[self.scale_ == 0] = 1.0
            self.components_slice_ = slice(None)
            self.n_components_ = reference.shape[1]
            return self

        n_components = self.config.n_components
        if n_components == "kaiser":
            full = PCA().fit(reference)
            n_components = int(np.sum(full.explained_variance_ > full.explained_variance_.mean()))
        self.pca_ = PCA(n_components=n_components, whiten=self.config.whiten).fit(reference)

        ratio = self.pca_.explained_variance_ratio_
        if self.config.variance_range is None:
            self.components_slice_ = slice(None)
        else:
            low, high = self.config.variance_range
            cumulative = np.cumsum(ratio)
            start = int(np.searchsorted(cumulative, low, side="left"))
            stop = int(np.searchsorted(cumulative, high, side="right"))
            if stop <= start:
                raise ValueError(f"В диапазон дисперсии {self.config.variance_range} не попала ни одна компонента")
            self.components_slice_ = slice(start, stop)
        selected = ratio[self.components_slice_]
        self.n_components_ = len(selected)
        self.explained_variance_ = float(selected.sum())
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mean_"):
            raise RuntimeError("Сначала вызовите fit")
        if self.pca_ is None:
            return (features - self.mean_) / self.scale_
        return self.pca_.transform(features)[:, self.components_slice_]
