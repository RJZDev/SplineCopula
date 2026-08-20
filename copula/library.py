"""Bivariate copulas backed by pyvinecopulib.

This module provides a standard-library alternative that is interchangeable
with the custom implementations in ``copula.explicit``.
"""

import numpy as np
import pyvinecopulib as pv


def _coordinates(x, y):
    """Broadcast and validate coordinates in the unit square."""
    x, y = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
    )

    if (
        np.any(~np.isfinite(x))
        or np.any(~np.isfinite(y))
        or np.any((x < 0) | (x > 1))
        or np.any((y < 0) | (y > 1))
    ):
        raise ValueError("copula coordinates must lie in [0, 1]")

    return x, y


def _scalar(value, name):
    """Return a finite scalar parameter."""
    parameter = np.asarray(value, dtype=float)
    if parameter.ndim != 0 or not np.isfinite(parameter):
        raise ValueError(f"{name} must be a finite scalar")
    return float(parameter)


def _size(size):
    """Return a positive integer sample size."""
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("sample size must be a positive integer")
    return int(size)


def _bicop(family, parameter=None):
    """Construct a pyvinecopulib bivariate copula."""
    if parameter is None:
        return pv.Bicop(family=family)

    parameters = np.array([[parameter]], dtype=float)
    return pv.Bicop(family=family, parameters=parameters)


class Copula:
    """Common interface for pyvinecopulib-backed bivariate copulas."""

    def __call__(self, x, y):
        return self.cdf(x, y)

    def cdf(self, x, y):
        """Evaluate the library copula CDF at broadcast coordinates."""
        x, y = _coordinates(x, y)
        points = np.column_stack((x.ravel(), y.ravel()))
        values = np.asarray(self._model.cdf(points), dtype=float)
        values = values.reshape(x.shape)

        # pyvinecopulib clips boundary inputs for numerical stability.
        values = np.where((x == 0) | (y == 0), 0.0, values)
        values = np.where(x == 1, y, values)
        values = np.where(y == 1, x, values)
        return values

    def sample(self, size, rng):
        """Draw bivariate observations using pyvinecopulib."""
        # Derive pyvinecopulib's seeds from the caller's NumPy generator.
        seeds = rng.integers(0, 2**31, size=4).tolist()
        observations = self._model.simulate(n=_size(size), seeds=seeds)
        return np.asarray(observations, dtype=float)


class IndependenceCopula(Copula):
    """pyvinecopulib independence copula."""

    family = "independence"

    def __init__(self):
        self._model = _bicop(pv.BicopFamily.indep)


class FrankCopula(Copula):
    """pyvinecopulib Frank copula with parameter theta."""

    family = "frank"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Frank theta")
        if abs(self.theta) < 1e-12:
            self._model = _bicop(pv.BicopFamily.indep)
        else:
            self._model = _bicop(pv.BicopFamily.frank, self.theta)


class GumbelCopula(Copula):
    """pyvinecopulib Gumbel copula with parameter theta >= 1."""

    family = "gumbel"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Gumbel theta")
        if self.theta < 1:
            raise ValueError("Gumbel theta must be at least 1")
        if abs(self.theta - 1) < 1e-12:
            self._model = _bicop(pv.BicopFamily.indep)
        else:
            self._model = _bicop(pv.BicopFamily.gumbel, self.theta)


class ClaytonCopula(Copula):
    """pyvinecopulib Clayton copula on the paper's theta >= 0 domain."""

    family = "clayton"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Clayton theta")
        if self.theta < 0:
            raise ValueError("Clayton theta must be nonnegative")
        if self.theta < 1e-12:
            self._model = _bicop(pv.BicopFamily.indep)
        else:
            self._model = _bicop(pv.BicopFamily.clayton, self.theta)


class GaussianCopula(Copula):
    """pyvinecopulib bivariate Gaussian copula with correlation rho."""

    family = "gaussian"

    def __init__(self, rho):
        self.rho = _scalar(rho, "Gaussian rho")
        if not -1 < self.rho < 1:
            raise ValueError("Gaussian rho must lie in (-1, 1)")
        if abs(self.rho) < 1e-12:
            self._model = _bicop(pv.BicopFamily.indep)
        else:
            self._model = _bicop(pv.BicopFamily.gaussian, self.rho)
