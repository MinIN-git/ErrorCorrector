from dataclasses import asdict, dataclass, field

import numpy as np

from src.corrector.dispatcher import ClusterDispatcher
from src.corrector.projection import ProjectionConfig, Projector
from src.corrector.separators import FittedSeparator, fit_separator


@dataclass(frozen=True)
class CorrectorConfig:
    """`n_clusters=1` is the simplified corrector, `n_clusters>1` the full one."""

    separator: str = "lda"
    n_clusters: int = 1
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    threshold: str = "native"
    random_state: int = 42

    @property
    def architecture(self) -> str:
        return "simple" if self.n_clusters == 1 else "full"

    def describe(self, include_projection: bool = True) -> dict[str, str]:
        """Human-readable settings of the architecture (separator excluded): logged as
        `<architecture>.<key>` params so that a run shows how simple / full were set up."""
        projection = self.projection
        threshold = {
            "native": "родной predict сепаратора",
            "balanced": "Youden (max TPR-FPR) по ROC на обучающих данных",
        }[self.threshold]
        if self.n_clusters == 1:
            dispatcher = "нет (1 кластер)"
            local = "все старые классы против всего нового класса"
        else:
            dispatcher = f"KMeans(k={self.n_clusters}, n_init=10) по новому классу в пространстве проекции"
            local = f"для каждого из {self.n_clusters} кластеров: все старые классы против кластера"
            threshold += ", свой у каждого кластера"
        described = {
            "n_clusters": str(self.n_clusters),
            "dispatcher": dispatcher,
            "local_separators": local,
            "threshold": threshold,
            "score": "центрирован по порогу; > 0 -> новый класс",
        }
        if include_projection:
            described.update({
                "projection": projection.method,
                "n_components": "все" if projection.n_components is None else str(projection.n_components),
                "whiten": "да" if projection.whiten else "нет",
                "fit_on": {
                    "negative": "старые классы (CR+WR)",
                    "positive": "новый класс",
                    "all": "старые + новый",
                }[projection.fit_on],
                "variance_range": "нет" if projection.variance_range is None
                else f"{projection.variance_range[0]}-{projection.variance_range[1]}",
            })
        return described

    def as_params(self) -> dict:
        params = {key: value for key, value in asdict(self).items() if key != "projection"}
        params["architecture"] = self.architecture
        params.update(self.projection.as_params())
        return params


class ErrorCorrector:
    """projection -> dispatcher (KMeans over positives) -> one separator per cluster.

    Each local separator is fitted on *all* negatives vs. the positives of its
    cluster (as in the paper). `decision_function > 0` means "positive" (new
    class / error).
    """

    def __init__(self, config: CorrectorConfig | None = None):
        self.config = config or CorrectorConfig()

    def fit(self, negatives: np.ndarray, positives: np.ndarray) -> "ErrorCorrector":
        negatives, positives = _check(negatives), _check(positives)
        if negatives.shape[1] != positives.shape[1]:
            raise ValueError("negatives и positives должны иметь одинаковое число признаков")

        self.projector_ = Projector(self.config.projection).fit(negatives, positives)
        neg, pos = self.projector_.transform(negatives), self.projector_.transform(positives)

        self.dispatcher_ = ClusterDispatcher(
            self.config.n_clusters, self.config.random_state
        ).fit(pos)

        self.separators_: list[FittedSeparator] = []
        for cluster in range(self.config.n_clusters):
            cluster_pos = pos[self.dispatcher_.labels_ == cluster]
            X = np.vstack((neg, cluster_pos))
            y = np.r_[np.zeros(len(neg), dtype=int), np.ones(len(cluster_pos), dtype=int)]
            self.separators_.append(
                fit_separator(
                    self.config.separator, X, y,
                    threshold=self.config.threshold,
                    random_state=self.config.random_state,
                )
            )
        return self

    @property
    def cluster_sizes_(self) -> np.ndarray:
        return self.dispatcher_.cluster_sizes_

    def transform(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.projector_.transform(_check(features))

    def dispatch(self, features: np.ndarray) -> np.ndarray:
        return self.dispatcher_.predict(self.transform(features))

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        projected = self.transform(features)
        clusters = self.dispatcher_.predict(projected)
        scores = np.empty(len(projected), dtype=float)
        for cluster, separator in enumerate(self.separators_):
            mask = clusters == cluster
            if mask.any():
                scores[mask] = separator.score(projected[mask])
        return scores

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.decision_function(features) > 0

    def _check_fitted(self) -> None:
        if not hasattr(self, "separators_"):
            raise RuntimeError("Сначала вызовите fit")


def _check(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("Ожидается непустая матрица объекты x признаки")
    if not np.isfinite(features).all():
        raise ValueError("Матрица признаков содержит NaN или inf")
    return features
