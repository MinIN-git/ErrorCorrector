import numpy as np
from sklearn.cluster import KMeans


class ClusterDispatcher:
    """Assigns a sample to the nearest cluster of positive (error / new-class) samples.

    With ``n_clusters=1`` every sample goes to the single separator, which is
    exactly the simplified corrector.
    """

    def __init__(self, n_clusters: int = 1, random_state: int = 42):
        if n_clusters < 1:
            raise ValueError("n_clusters должен быть положительным")
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, positives: np.ndarray) -> "ClusterDispatcher":
        if self.n_clusters > len(positives):
            raise ValueError("n_clusters не может превышать число positive-объектов")
        if self.n_clusters == 1:
            self.kmeans_ = None
            self.centroids_ = positives.mean(axis=0, keepdims=True)
            self.labels_ = np.zeros(len(positives), dtype=int)
        else:
            self.kmeans_ = KMeans(
                n_clusters=self.n_clusters, random_state=self.random_state, n_init=10
            ).fit(positives)
            self.centroids_ = self.kmeans_.cluster_centers_
            self.labels_ = self.kmeans_.labels_
        self.cluster_sizes_ = np.bincount(self.labels_, minlength=self.n_clusters)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "centroids_"):
            raise RuntimeError("Сначала вызовите fit")
        if self.kmeans_ is None:
            return np.zeros(len(features), dtype=int)
        return self.kmeans_.predict(features)
