"""Registry of separation methods.

Every method is an sklearn classifier trained on (X, y) with y=1 for the
positive side (new class / error). `FittedSeparator.score` returns a score
centred on the decision threshold: `score > 0` means positive. This makes
scores of different local separators comparable in the multi-cluster corrector.
"""
from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC


THRESHOLDS = ("native", "balanced")


class FisherDiscriminant(ClassifierMixin, BaseEstimator):
    """Fisher linear discriminant from the paper / MATLAB corrector.

    direction = (S_neg + S_pos + ridge)^-1 (mean_pos - mean_neg), normalised;
    the intercept is the balanced-accuracy threshold on the training data.
    """

    def __init__(self, regularization: float = 1e-6):
        self.regularization = regularization

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FisherDiscriminant":
        X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
        negatives, positives = X[y == 0], X[y == 1]
        covariance = _covariance(negatives) + _covariance(positives)
        ridge = self.regularization * max(np.trace(covariance) / covariance.shape[0], 1.0)
        covariance += ridge * np.eye(covariance.shape[0])
        direction = np.linalg.pinv(covariance) @ (positives.mean(axis=0) - negatives.mean(axis=0))
        norm = np.linalg.norm(direction)
        if norm == 0:
            raise ValueError("Средние классов совпадают: Fisher-направление не определено")
        self.coef_ = direction / norm
        self.intercept_ = balanced_threshold(y, X @ self.coef_)
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ - self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)


def _xgb(random_state: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=20, max_depth=4, learning_rate=0.05, random_state=random_state, n_jobs=-1
    )


# Hyper-parameters are the ones used in the separability notebooks.
SEPARATORS: dict[str, Callable[[int], BaseEstimator]] = {
    "fisher": lambda random_state: FisherDiscriminant(),
    "lda": lambda random_state: LinearDiscriminantAnalysis(),
    "svm": lambda random_state: LinearSVC(dual=False),
    "logreg": lambda random_state: LogisticRegression(solver="liblinear"),
    "rf": lambda random_state: RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=2, max_features="sqrt",
        random_state=random_state, n_jobs=-1,
    ),
    "xgb": _xgb,
    "knn": lambda random_state: KNeighborsClassifier(n_neighbors=30, n_jobs=-1),
}


class FittedSeparator:
    def __init__(self, estimator: BaseEstimator, threshold: float):
        self.estimator = estimator
        self.threshold = threshold

    def score(self, X: np.ndarray) -> np.ndarray:
        return raw_score(self.estimator, X) - self.threshold


def fit_separator(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    threshold: str = "native",
    random_state: int = 42,
) -> FittedSeparator:
    """`threshold="native"` - the estimator's own `predict` rule;
    `"balanced"` - Youden threshold on the training data (as in MATLAB)."""
    if name not in SEPARATORS:
        raise ValueError(f"Неизвестный сепаратор {name!r}. Доступны: {', '.join(SEPARATORS)}")
    if threshold not in THRESHOLDS:
        raise ValueError(f"threshold: допустимы {THRESHOLDS}")
    estimator = SEPARATORS[name](random_state).fit(X, y)
    if threshold == "balanced":
        value = balanced_threshold(y, raw_score(estimator, X))
    else:
        value = 0.0 if hasattr(estimator, "decision_function") else 0.5
    return FittedSeparator(estimator, value)


def raw_score(estimator: BaseEstimator, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.ravel(estimator.decision_function(X))
    return estimator.predict_proba(X)[:, 1]


def balanced_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising (TPR + TNR) / 2; predictions are `scores > threshold`."""
    fpr, tpr, thresholds = roc_curve(y, scores)
    best = int(np.argmax(tpr - fpr))
    if not np.isfinite(thresholds[best]):  # best is "nothing is positive"
        return float(np.max(scores))
    # roc_curve uses `>=`; move just below the cut so that `>` gives the same split.
    return float(np.nextafter(thresholds[best], -np.inf))


def _covariance(features: np.ndarray) -> np.ndarray:
    if len(features) < 2:
        return np.zeros((features.shape[1], features.shape[1]))
    return np.atleast_2d(np.cov(features, rowvar=False))
