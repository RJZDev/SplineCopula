"""Construction of the theta grids that define the spline mesh."""

import numpy as np


# ---------------------------------------------------------------------------
# Theta-grid representation and validation
# ---------------------------------------------------------------------------

class ThetaGrid:
    """Finite square grid of values on the uniform mesh ``Omega_n``."""

    def __init__(self, values):
        values = np.asarray(values, dtype=float)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ValueError("theta values must form a square 2D array")
        if values.shape[0] < 2:
            raise ValueError("a theta grid must contain at least two nodes per axis")
        if np.any(~np.isfinite(values)):
            raise ValueError("theta values must be finite")

        self.values = values
        self.n = values.shape[0] - 1

    @property
    def shape(self):
        """Shape of the underlying ``(n+1) x (n+1)`` array."""
        return self.values.shape

    # -----------------------------------------------------------------------
    # Theoretical construction from a configured function
    # -----------------------------------------------------------------------

    @classmethod
    def from_function(cls, function, n):
        """Build a ThetaGrid from ``function`` evaluated on Omega_n."""
        if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1:
            raise ValueError("n must be a positive integer")
        n = int(n)

        knots = np.linspace(0.0, 1.0, n + 1)
        x, y = np.meshgrid(knots, knots, indexing="ij")
        values = np.asarray(function(x, y), dtype=float)
        try:
            values = np.broadcast_to(values, x.shape).copy()
        except ValueError:
            raise ValueError(
                "function must return a scalar or values compatible with Omega_n"
            ) from None

        return cls(values)

    # -----------------------------------------------------------------------
    # Empirical construction from bivariate observations
    # -----------------------------------------------------------------------

    @classmethod
    def from_sample(cls, observations):
        """Build a ThetaGrid from observations via the empirical copula on Omega_n."""
        observations = np.asarray(observations, dtype=float)

        if observations.ndim != 2 or observations.shape[1] != 2:
            raise ValueError("observations must have shape (n, 2)")

        n = len(observations)
        if n < 2 or np.any(~np.isfinite(observations)):
            raise ValueError("at least two finite observations are required")

        x_has_ties = len(np.unique(observations[:, 0])) < n
        y_has_ties = len(np.unique(observations[:, 1])) < n
        if x_has_ties or y_has_ties:
            raise ValueError("the empirical copula assumes no marginal ties")

        ranks = np.empty((n, 2), dtype=int)
        ranks[np.argsort(observations[:, 0]), 0] = np.arange(1, n + 1)
        ranks[np.argsort(observations[:, 1]), 1] = np.arange(1, n + 1)

        counts = np.zeros((n + 1, n + 1), dtype=float)
        np.add.at(counts, (ranks[:, 0], ranks[:, 1]), 1)

        cumulative_counts = counts.cumsum(axis=0).cumsum(axis=1)
        return cls(cumulative_counts / n)
