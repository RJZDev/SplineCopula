"""Shared objects used by the test modules."""

from copula.explicit import (
    ClaytonCopula,
    FrankCopula,
    GaussianCopula,
    GumbelCopula,
)
from copula.spearman import parameter_for_spearman


PAPER_COPULA_CLASSES = (
    FrankCopula,
    GumbelCopula,
    ClaytonCopula,
    GaussianCopula,
)


def copulas_with_spearman_rho(target_rho):
    """Construct each supported copula at a common Spearman correlation."""
    return tuple(
        copula_class(parameter_for_spearman(copula_class, target_rho))
        for copula_class in PAPER_COPULA_CLASSES
    )
