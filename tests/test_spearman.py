"""Tests for Spearman correlation and parameter calibration."""

import unittest

from copula.explicit import FrankCopula
from copula.spearman import parameter_for_spearman, spearman_rho
from tests.common import copulas_with_spearman_rho


class SpearmanCalibrationTests(unittest.TestCase):
    def test_calibration_reaches_positive_target(self):
        for copula in copulas_with_spearman_rho(0.5):
            with self.subTest(copula=type(copula).__name__):
                self.assertAlmostEqual(spearman_rho(copula), 0.5, places=10)

    def test_frank_calibration_reaches_negative_target(self):
        theta = parameter_for_spearman(FrankCopula, -0.5)
        copula = FrankCopula(theta)

        self.assertLess(theta, 0)
        self.assertAlmostEqual(spearman_rho(copula), -0.5, places=10)
