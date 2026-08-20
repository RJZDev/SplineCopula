"""Convert a desired Spearman rank correlation into a copula parameter.
- Given a configured copula C_theta, calculate its population Spearman correlation.
- Given a desired Spearman correlation, find the copula parameter theta that produces it.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Spearman correlation of a configured copula
# ---------------------------------------------------------------------------

def spearman_rho(copula, quadrature_order=64):
    """Evaluate Spearman's rho for a configured copula.

    Gauss--Legendre quadrature evaluates

        rho_S = 12 integral_0^1 integral_0^1 C(u, v) du dv - 3.

    The nodes lie strictly inside the unit square, avoiding endpoint
    singularities in formulas involving logarithms or inverse normal CDFs.
    """

    # Use the exact formula for Gaussian copula's population Spearman rho
    if getattr(copula, "family", None) == "gaussian":
        return float(6.0 * np.arcsin(copula.rho / 2.0) / np.pi)

    if quadrature_order < 2:
        raise ValueError("quadrature_order must be at least 2")

    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    points = (nodes + 1.0) / 2.0
    weights = weights / 2.0

    values = np.asarray(copula(points[:, None], points[None, :]), dtype=float)
    integral = weights @ values @ weights
    return float(12.0 * integral - 3.0)


# ---------------------------------------------------------------------------
# Parameter calibration for the four families used in the paper
# ---------------------------------------------------------------------------

def parameter_for_spearman(copula_class, target_rho, quadrature_order=64):
    """Return the family parameter that produces ``target_rho``.

    Gaussian calibration has an exact inverse.  Frank, Gumbel, and Clayton
    are calibrated by monotone bisection using the copula formulas themselves.
    """
    target_rho = float(target_rho)
    if not np.isfinite(target_rho) or not -1.0 < target_rho < 1.0:
        raise ValueError("target_rho must be finite and lie strictly in (-1, 1)")

    family = getattr(copula_class, "family", None)
    supported = {"frank", "gumbel", "clayton", "gaussian"}
    if family not in supported:
        raise TypeError("copula_class must be one of the four paper copula classes")

    if family in ("gumbel", "clayton") and target_rho < 0.0:
        raise ValueError(f"{copula_class.__name__} does not represent negative dependence")

    if family == "gaussian":
        return float(2.0 * np.sin(np.pi * target_rho / 6.0))

    if target_rho == 0.0:
        return 1.0 if family == "gumbel" else 0.0

    sign = -1.0 if target_rho < 0.0 else 1.0
    positive_target = abs(target_rho)

    lower = 1.0 if family == "gumbel" else 0.0
    upper = 2.0 if family == "gumbel" else 1.0

    def correlation(parameter):
        configured_parameter = sign * parameter if family == "frank" else parameter
        return abs(spearman_rho(copula_class(configured_parameter), quadrature_order))

    while correlation(upper) < positive_target:
        upper *= 2.0

    for _ in range(60):
        midpoint = (lower + upper) / 2.0
        if correlation(midpoint) < positive_target:
            lower = midpoint
        else:
            upper = midpoint

    parameter = (lower + upper) / 2.0
    return sign * parameter if family == "frank" else parameter
