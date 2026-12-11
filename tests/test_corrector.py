import numpy as np
import pytest

from src.corrector import SEPARATORS, CorrectorConfig, ErrorCorrector, ProjectionConfig
from src.metrics import binary_metrics


def blobs(seed: int = 0, n: int = 400, dim: int = 20):
    """Negatives around 0; positives in three separate clusters."""
    rng = np.random.default_rng(seed)
    negatives = rng.normal(size=(n, dim))
    centres = np.zeros((3, dim))
    for i in range(3):
        centres[i, i] = 4.0
    positives = np.vstack([rng.normal(loc=c, size=(n // 3, dim)) for c in centres])
    return negatives, positives


@pytest.mark.parametrize("separator", list(SEPARATORS))
@pytest.mark.parametrize("n_clusters", [1, 3])
def test_every_separator_works_in_both_architectures(separator, n_clusters):
    train_neg, train_pos = blobs(0)
    test_neg, test_pos = blobs(1)
    config = CorrectorConfig(
        separator=separator, n_clusters=n_clusters,
        projection=ProjectionConfig(n_components=10, whiten=False, fit_on="all"),
    )
    corrector = ErrorCorrector(config).fit(train_neg, train_pos)
    X = np.vstack((test_neg, test_pos))
    y = np.r_[np.zeros(len(test_neg), bool), np.ones(len(test_pos), bool)]
    metrics = binary_metrics(y, corrector.decision_function(X))
    assert metrics["auc"] > 0.9
    assert metrics["balanced_accuracy"] > 0.8
    assert corrector.cluster_sizes_.sum() == len(train_pos)


def test_full_architecture_beats_simple_on_multimodal_errors():
    train_neg, train_pos = blobs(0)
    test_neg, test_pos = blobs(1)
    X = np.vstack((test_neg, test_pos))
    y = np.r_[np.zeros(len(test_neg), bool), np.ones(len(test_pos), bool)]
    auc = {}
    for n_clusters in (1, 3):
        config = CorrectorConfig(separator="fisher", n_clusters=n_clusters,
                                 projection=ProjectionConfig(method="none", whiten=False))
        auc[n_clusters] = binary_metrics(y, ErrorCorrector(config).fit(train_neg, train_pos).decision_function(X))["auc"]
    assert auc[3] >= auc[1]


def test_projection_options():
    negatives, positives = blobs(0)
    for projection, expected in [
        (ProjectionConfig(method="none"), 20),
        (ProjectionConfig(n_components=8), 8),
        (ProjectionConfig(n_components=None, variance_range=(0.5, 0.99)), None),
        (ProjectionConfig(n_components="kaiser"), None),
    ]:
        corrector = ErrorCorrector(CorrectorConfig(projection=projection)).fit(negatives, positives)
        n = corrector.projector_.n_components_
        assert corrector.transform(negatives).shape[1] == n
        if expected is not None:
            assert n == expected


def test_balanced_threshold():
    negatives, positives = blobs(0)
    config = CorrectorConfig(separator="rf", threshold="balanced")
    corrector = ErrorCorrector(config).fit(negatives, positives)
    assert corrector.predict(positives).mean() > 0.8
