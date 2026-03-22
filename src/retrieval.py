from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class CosineRetriever:
    def __init__(self):
        self._index = NearestNeighbors(metric="cosine", algorithm="brute")
        self._fitted = False
        self._n_samples = 0

    def fit(self, vectors: np.ndarray) -> None:
        self._index.fit(vectors)
        self._fitted = True
        self._n_samples = vectors.shape[0]

    def query(self, vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Retriever is not fitted.")
        n_neighbors = max(1, min(top_k, self._n_samples))
        distances, indices = self._index.kneighbors(vector.reshape(1, -1), n_neighbors=n_neighbors)
        similarities = 1.0 - distances[0]
        return indices[0], similarities
