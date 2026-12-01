"""Reference distributions fitted on early-life training equipment."""
import numpy as np
from sklearn.covariance import LedoitWolf


class JointMonitor:
    """Marginal maximum |z| and joint squared Mahalanobis distance on identical channels."""

    def fit(self, healthy):
        matrix = np.asarray(healthy, dtype=float)
        scale = matrix.std(axis=0)
        self.informative = scale > 1e-6
        if not self.informative.any():
            raise ValueError("Healthy reference has no varying sensor channels")
        self.center = matrix[:, self.informative].mean(axis=0)
        self.scale = scale[self.informative]
        self.covariance = LedoitWolf().fit(self.standardize(healthy))
        return self

    def standardize(self, values):
        return (np.asarray(values)[:, self.informative] - self.center) / self.scale

    def scores(self, values):
        z = self.standardize(values)
        return np.abs(z).max(axis=1), self.covariance.mahalanobis(z)
