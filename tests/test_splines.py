"""Tests shared by the bilinear and biquadratic spline copulas."""

import unittest

import numpy as np

from copula.explicit import IndependenceCopula
from splines import BilinearSpline, BiquadraticSpline
from splines.theta import ThetaGrid


class SplineTests(unittest.TestCase):
    def setUp(self):
        self.theta_grid = ThetaGrid.from_function(IndependenceCopula(), n=6)

    def test_both_splines_reproduce_independence(self):
        u, v = np.meshgrid(
            np.linspace(0, 1, 101),
            np.linspace(0, 1, 101),
            indexing="ij",
        )

        spline_classes = (BilinearSpline, BiquadraticSpline)
        for spline_class in spline_classes:
            with self.subTest(spline=spline_class.__name__):
                estimate = spline_class(self.theta_grid)(u, v)
                np.testing.assert_allclose(estimate, u * v, atol=2e-15)

    def test_both_splines_reject_invalid_coordinates(self):
        invalid_inputs = (
            (-0.01, 0.5),
            (1.01, 0.5),
            (0.5, -0.01),
            (0.5, 1.01),
            (np.nan, 0.5),
            (0.5, np.nan),
            (np.inf, 0.5),
            (0.5, -np.inf),
            (np.array([0.25, 1.01]), 0.5),
            (0.5, np.array([0.25, np.nan])),
        )

        spline_classes = (BilinearSpline, BiquadraticSpline)
        for spline_class in spline_classes:
            spline = spline_class(self.theta_grid)
            for x, y in invalid_inputs:
                with self.subTest(spline=spline_class.__name__, x=x, y=y):
                    with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                        spline(x, y)
