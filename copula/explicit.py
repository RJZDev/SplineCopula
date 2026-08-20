"""Copulas used in the numerical experiments.

Each object represents one configured copula.  Calling the object evaluates
its distribution function, while ``sample`` draws bivariate observations.
"""

from statistics import NormalDist

import numpy as np

# Refer to https://en.wikipedia.org/wiki/Copula_(statistics)#Most_important_Archimedean_copulas

# ---------------------------------------------------------------------------
# Shared validation and boundary handling
# ---------------------------------------------------------------------------

def _coordinates(x, y):
    """Broadcast and validate points in the unit square."""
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
    """Return a finite scalar family parameter."""
    value = np.asarray(value, dtype=float)
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return float(value)


def _size(size):
    """Return a positive integer sample size."""
    if isinstance(size, (bool, np.bool_)) or int(size) != size or size < 1:
        raise ValueError("sample size must be a positive integer")
    return int(size)


def _boundary_values(x, y):
    """Prepare the grounded and uniform-margin copula boundaries."""
    values = np.zeros_like(x)
    top = (x == 1) | (y == 1)
    values[top] = np.where(x[top] == 1, y[top], x[top])
    interior = (x > 0) & (y > 0) & ~top
    return values, interior


# ---------------------------------------------------------------------------
# Common copula behavior
# ---------------------------------------------------------------------------

class Copula:
    """Bivariate copula that can be evaluated by calling the object."""

    def __call__(self, x, y):
        """Evaluate the subclass's copula distribution function."""
        return self.cdf(x, y)


# ---------------------------------------------------------------------------
# Reference case: independence
# ---------------------------------------------------------------------------

class IndependenceCopula(Copula):
    r"""Independence copula, ``C(x,y)=xy``."""

    family = "independence"

    def cdf(self, x, y):
        x, y = _coordinates(x, y)
        return x * y

    def sample(self, size, rng):
        """Draw independent bivariate uniform observations."""
        return rng.random((_size(size), 2))


# ---------------------------------------------------------------------------
# Bivariate Archimedean copulas
# ---------------------------------------------------------------------------

class FrankCopula(Copula):
    r"""Frank copula with parameter ``theta``.

    C_theta(x,y) = -(1/theta)*log(
        1 + ((exp(-theta*x)-1)*(exp(-theta*y)-1)) / (exp(-theta)-1)
    )

    ``theta=0`` is accepted as the independence limit.
    """

    family = "frank"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Frank theta")

    def cdf(self, x, y):
        x, y = _coordinates(x, y)
        values, interior = _boundary_values(x, y)

        # At theta=0, the Frank family converges to independence.
        if abs(self.theta) < 1e-12:
            values[interior] = x[interior] * y[interior]
        else:
            # C_theta(x,y) = -(1/theta) log(1 + numerator/denominator).
            # numerator = (exp(-theta*x)-1)(exp(-theta*y)-1)
            numerator = (
                np.expm1(-self.theta * x[interior])
                * np.expm1(-self.theta * y[interior])
            )

            # denominator = exp(-theta)-1
            denominator = np.expm1(-self.theta)

            # -(1/theta) log(1 + numerator/denominator)
            values[interior] = -np.log1p(
                numerator / denominator
            ) / self.theta

        return values

    def sample(self, size, rng):
        """Draw bivariate Frank observations by conditional inversion."""
        size = _size(size)

        # Near theta=0, use the independence limit: uniform (x,y) pairs.
        if abs(self.theta) < 1e-12:
            return rng.random((size, 2))

        # Draw x uniformly, then invert the conditional distribution of y.
        x, probability = rng.random((2, size))
        exp_x = np.exp(-self.theta * x)
        exp_theta = np.exp(-self.theta)
        fraction = probability * (1 - exp_theta) / (
            probability * (exp_x - 1) - exp_x
        )
        y = -np.log1p(fraction) / self.theta
        return np.column_stack((x, y))


class GumbelCopula(Copula):
    """Gumbel copula with parameter theta >= 1.

    C_theta(x,y) = exp(
        -((-log(x))^theta + (-log(y))^theta)^(1/theta)
    )
    """

    family = "gumbel"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Gumbel theta")
        if self.theta < 1:
            raise ValueError("Gumbel theta must be at least 1")

    def cdf(self, x, y):
        x, y = _coordinates(x, y)
        values, interior = _boundary_values(x, y)

        # The manuscript omits the minus sign before log(x);
        # the standard real-valued Gumbel formula uses (-log(x))^theta.

        # neg_log_power_sum = -log(x))^theta + (-log(y))^theta
        neg_log_power_sum = (
            (-np.log(x[interior])) ** self.theta
            + (-np.log(y[interior])) ** self.theta
        )
        values[interior] = np.exp(-(neg_log_power_sum ** (1 / self.theta)))
        return values

    def sample(self, size, rng):
        """Draw bivariate Gumbel observations using positive stable frailty."""
        size = _size(size)
        if abs(self.theta - 1) < 1e-12:
            return rng.random((size, 2))

        # Generate the positive stable frailty for the Archimedean mixture.
        alpha = 1 / self.theta
        angle = rng.uniform(0, np.pi, size)
        exponential = rng.exponential(size=size)
        stable = (
            np.sin(alpha * angle) / np.sin(angle) ** (1 / alpha)
            * (np.sin((1 - alpha) * angle) / exponential)
            ** ((1 - alpha) / alpha)
        )
        exponentials = rng.exponential(size=(size, 2))
        return np.exp(-(exponentials / stable[:, None]) ** alpha)


class ClaytonCopula(Copula):
    """Positive-dependence Clayton copula with theta >= 0.

    C_theta(x,y) = max(x^(-theta) + y^(-theta) - 1, 0)^(-1/theta)

    theta=0 is accepted as the independence limit.
    """

    family = "clayton"

    def __init__(self, theta):
        self.theta = _scalar(theta, "Clayton theta")
        if self.theta < 0:
            raise ValueError("Clayton theta must be nonnegative")

    def cdf(self, x, y):
        x, y = _coordinates(x, y)
        values, interior = _boundary_values(x, y)

        # At theta=0, the Clayton family converges to independence.
        if self.theta < 1e-12:
            values[interior] = x[interior] * y[interior]
        else:
            # base = x^(-theta) + y^(-theta) - 1
            base = (
                x[interior] ** (-self.theta)
                + y[interior] ** (-self.theta)
                - 1
            )

            # C_theta(x,y) = max(base, 0)^(-1/theta)
            values[interior] = np.maximum(base, 0) ** (-1 / self.theta)

        return values

    def sample(self, size, rng):
        """Draw bivariate Clayton observations using gamma frailty."""
        size = _size(size)

        # Near theta=0, use the independence limit: uniform (x,y) pairs.
        if self.theta < 1e-12:
            return rng.random((size, 2))

        # Clayton sampling uses its gamma frailty representation.
        frailty = rng.gamma(1 / self.theta, 1, size)
        exponentials = rng.exponential(size=(size, 2))
        return (1 + exponentials / frailty[:, None]) ** (-1 / self.theta)


# ---------------------------------------------------------------------------
# Bivariate Gaussian copula
# ---------------------------------------------------------------------------

class GaussianCopula(Copula):
    """Bivariate Gaussian copula with correlation -1 < rho < 1.

    C_rho(x,y) = Phi_rho(Phi^(-1)(x), Phi^(-1)(y))

    Phi is the standard-normal CDF, and Phi_rho is the bivariate
    standard-normal CDF with correlation rho.
    """

    family = "gaussian"

    def __init__(self, rho):
        self.rho = _scalar(rho, "Gaussian rho")
        if not -1 < self.rho < 1:
            raise ValueError("Gaussian rho must lie in (-1, 1)")

    def cdf(self, x, y):
        x, y = _coordinates(x, y)
        values, interior = _boundary_values(x, y)

        # C_rho(x,y) = Phi_rho(Phi^(-1)(x), Phi^(-1)(y))
        values[interior] = _gaussian_cdf(
            x[interior],
            y[interior],
            self.rho,
        )
        return values

    def sample(self, size, rng):
        """Draw bivariate Gaussian-copula observations from normal variables."""
        size = _size(size)

        # Correlate two normal samples, then transform both margins to uniform.
        z1, z2 = rng.standard_normal((2, size))
        correlated = self.rho * z1 + np.sqrt(1 - self.rho ** 2) * z2
        return np.column_stack((_normal_cdf(z1), _normal_cdf(correlated)))


# ---------------------------------------------------------------------------
# Numerical helpers used only by the Gaussian copula
# ---------------------------------------------------------------------------

def _normal_ppf(values):
    """Vectorized standard-normal quantile."""
    inverse = np.frompyfunc(NormalDist().inv_cdf, 1, 1)
    return inverse(values).astype(float)


def _normal_cdf(values):
    """Vectorized standard-normal distribution function."""
    cdf = np.frompyfunc(NormalDist().cdf, 1, 1)
    return cdf(values).astype(float)


def _gaussian_cdf(x, y, rho):
    """Evaluate the Gaussian copula using Plackett's identity."""
    if abs(rho) < 1e-14:
        return x * y

    # normal_x = Phi^(-1)(x), normal_y = Phi^(-1)(y)
    normal_x, normal_y = _normal_ppf(x), _normal_ppf(y)

    # C_rho(x,y) = xy + integral_0^rho phi_r(normal_x,normal_y) dr
    nodes, weights = np.polynomial.legendre.leggauss(24)
    correlations = rho * (nodes + 1) / 2
    total = np.zeros_like(normal_x)

    # Approximate the integral over correlation by Gauss--Legendre quadrature.
    # Each loop iteration adds one weighted bivariate-normal density value.
    for correlation, weight in zip(correlations, weights):
        # denominator = 1-r^2
        denominator = 1 - correlation ** 2

        # exponent = -(z_x^2 - 2*r*z_x*z_y + z_y^2)/(2*(1-r^2))
        exponent = -(
            normal_x ** 2
            - 2 * correlation * normal_x * normal_y
            + normal_y ** 2
        ) / (2 * denominator)

        # phi_r(z_x,z_y): bivariate standard-normal density
        density = np.exp(exponent) / (
            2 * np.pi * np.sqrt(denominator)
        )
        total += weight * density

    # rho/2 rescales quadrature from [-1,1] to [0,rho].
    return x * y + rho * total / 2
