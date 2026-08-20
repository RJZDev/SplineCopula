"""Tests for theoretical and empirical theta grids."""

import unittest

import numpy as np

from copula.explicit import IndependenceCopula
from splines.theta import ThetaGrid


class ThetaGridTests(unittest.TestCase):
    def test_theoretical_grid_samples_copula_on_omega_n(self):
        theta_grid = ThetaGrid.from_function(IndependenceCopula(), n=6)
        knots = np.arange(7) / 6

        np.testing.assert_allclose(theta_grid.values, np.outer(knots, knots))
        self.assertEqual(theta_grid.n, 6)

    def test_function_grid_supports_bivariate_polynomials(self):
        n = 3
        knots = np.linspace(0.0, 1.0, n + 1)
        x, y = np.meshgrid(knots, knots, indexing="ij")

        functions = (
            (lambda x, y: 1, np.ones_like(x)),
            (lambda x, y: x, x),
            (lambda x, y: y, y),
            (lambda x, y: x * y, x * y),
            (lambda x, y: x**2, x**2),
            (lambda x, y: y**2, y**2),
            (lambda x, y: x * y**2, x * y**2),
            (lambda x, y: x**2 * y**2, x**2 * y**2),
        )

        for function, expected in functions:
            with self.subTest(function=function):
                theta_grid = ThetaGrid.from_function(function, n)
                np.testing.assert_array_equal(theta_grid.values, expected)

    def test_function_grid_rejects_incompatible_output_shape(self):
        def invalid_function(x, y):
            return np.zeros((2, 3))

        with self.assertRaisesRegex(ValueError, "compatible with Omega_n"):
            ThetaGrid.from_function(invalid_function, n=3)

    def test_empirical_grid_matches_rank_definition(self):
        observations = np.array(
            [[5, 100], [20, 7], [1, 5]],
            dtype=float,
        )
        expected = np.array([
            [0, 0, 0, 0],
            [0, 1, 1, 1],
            [0, 1, 1, 2],
            [0, 1, 2, 3],
        ]) / 3

        theta_grid = ThetaGrid.from_sample(observations)

        np.testing.assert_array_equal(theta_grid.values, expected)
