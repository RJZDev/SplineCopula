"""Tests for the explicit and library-backed copula families."""

import unittest

import numpy as np
from scipy.stats import spearmanr

from copula.explicit import (
    ClaytonCopula,
    FrankCopula,
    GaussianCopula,
    GumbelCopula,
)
from copula.library import (
    ClaytonCopula as LibClaytonCopula,
    FrankCopula as LibFrankCopula,
    GaussianCopula as LibGaussianCopula,
    GumbelCopula as LibGumbelCopula,
    IndependenceCopula as LibIndependenceCopula,
)
from copula.spearman import parameter_for_spearman, spearman_rho
from tests.common import copulas_with_spearman_rho


class CopulaTests(unittest.TestCase):
    def setUp(self):
        self.copulas_at_rho_half = copulas_with_spearman_rho(0.5)

    def test_boundaries_and_broadcasting(self):
        u = np.array([[0.0], [0.25], [1.0]])
        v = np.array([[0.0, 0.4, 1.0]])

        for copula in self.copulas_at_rho_half:
            with self.subTest(copula=type(copula).__name__):
                values = copula(u, v)
                self.assertEqual(values.shape, (3, 3))
                np.testing.assert_allclose(values[0, :], 0)
                np.testing.assert_allclose(values[:, 0], 0)
                np.testing.assert_allclose(values[-1, :], v[0])
                np.testing.assert_allclose(values[:, -1], u[:, 0])

    def test_natural_limits_reproduce_independence(self):
        u, v = np.meshgrid(
            np.linspace(0, 1, 21),
            np.linspace(0, 1, 21),
            indexing="ij",
        )
        independence_cases = (
            FrankCopula(theta=0),
            GumbelCopula(theta=1),
            ClaytonCopula(theta=0),
            GaussianCopula(rho=0),
        )

        for copula in independence_cases:
            with self.subTest(copula=type(copula).__name__):
                np.testing.assert_allclose(copula(u, v), u * v)

    def test_known_interior_values(self):
        self.assertAlmostEqual(
            GumbelCopula(theta=2)(0.5, 0.5),
            2 ** (-np.sqrt(2)),
            places=13,
        )
        self.assertAlmostEqual(
            ClaytonCopula(theta=2)(0.5, 0.5),
            1 / np.sqrt(7),
            places=13,
        )

        rho = 0.6
        expected_gaussian = 0.25 + np.arcsin(rho) / (2 * np.pi)
        self.assertAlmostEqual(
            GaussianCopula(rho=rho)(0.5, 0.5),
            expected_gaussian,
            places=13,
        )

    def test_samples_are_finite_uniform_pairs(self):
        negative_frank_theta = parameter_for_spearman(FrankCopula, -0.5)
        copulas = self.copulas_at_rho_half + (FrankCopula(negative_frank_theta),)

        for copula in copulas:
            with self.subTest(copula=type(copula).__name__):
                sample = copula.sample(
                    size=200,
                    rng=np.random.default_rng(17),
                )
                self.assertEqual(sample.shape, (200, 2))
                self.assertTrue(np.all(np.isfinite(sample)))
                self.assertTrue(np.all((sample >= 0) & (sample <= 1)))

    def test_parameter_domains_are_enforced(self):
        invalid_constructors = (
            lambda: GumbelCopula(theta=0.9),
            lambda: ClaytonCopula(theta=-0.1),
            lambda: GaussianCopula(rho=-1),
            lambda: GaussianCopula(rho=1),
        )

        for constructor in invalid_constructors:
            with self.subTest(constructor=constructor):
                with self.assertRaises(ValueError):
                    constructor()


class LibraryCopulaTests(unittest.TestCase):
    def test_spearman_calibration_accepts_library_classes(self):
        library_classes = (
            LibFrankCopula,
            LibGumbelCopula,
            LibClaytonCopula,
            LibGaussianCopula,
        )

        for copula_class in library_classes:
            with self.subTest(copula=copula_class.__name__):
                parameter = parameter_for_spearman(copula_class, 0.5)
                copula = copula_class(parameter)
                self.assertAlmostEqual(spearman_rho(copula), 0.5, places=10)

    def test_cdfs_agree_with_explicit_implementations(self):
        points = np.linspace(0.02, 0.98, 31)
        x, y = np.meshgrid(points, points, indexing="ij")
        cases = (
            (FrankCopula(-8.0), LibFrankCopula(-8.0), 2e-13),
            (FrankCopula(-1.0), LibFrankCopula(-1.0), 2e-13),
            (FrankCopula(1.0), LibFrankCopula(1.0), 2e-13),
            (FrankCopula(8.0), LibFrankCopula(8.0), 2e-13),
            (GumbelCopula(1.1), LibGumbelCopula(1.1), 2e-13),
            (GumbelCopula(2.0), LibGumbelCopula(2.0), 2e-13),
            (GumbelCopula(4.0), LibGumbelCopula(4.0), 2e-13),
            (ClaytonCopula(0.2), LibClaytonCopula(0.2), 2e-13),
            (ClaytonCopula(1.5), LibClaytonCopula(1.5), 2e-13),
            (ClaytonCopula(5.0), LibClaytonCopula(5.0), 2e-13),
            (GaussianCopula(-0.75), LibGaussianCopula(-0.75), 2e-5),
            (GaussianCopula(-0.2), LibGaussianCopula(-0.2), 2e-5),
            (GaussianCopula(0.2), LibGaussianCopula(0.2), 2e-5),
            (GaussianCopula(0.75), LibGaussianCopula(0.75), 2e-5),
        )

        for explicit, library, tolerance in cases:
            with self.subTest(copula=type(explicit).__name__):
                np.testing.assert_allclose(
                    library(x, y),
                    explicit(x, y),
                    atol=tolerance,
                    rtol=0,
                )

    def test_cdf_boundaries_agree_exactly(self):
        points = np.linspace(0.0, 1.0, 21)
        cases = (
            (FrankCopula(-3.446), LibFrankCopula(-3.446)),
            (FrankCopula(3.446), LibFrankCopula(3.446)),
            (GumbelCopula(1.5411), LibGumbelCopula(1.5411)),
            (ClaytonCopula(1.0759), LibClaytonCopula(1.0759)),
            (GaussianCopula(-0.5176), LibGaussianCopula(-0.5176)),
            (GaussianCopula(0.5176), LibGaussianCopula(0.5176)),
        )

        for explicit, library in cases:
            with self.subTest(copula=type(explicit).__name__):
                for x, y in (
                    (points, 0.0),
                    (0.0, points),
                    (points, 1.0),
                    (1.0, points),
                ):
                    np.testing.assert_array_equal(library(x, y), explicit(x, y))

    def test_independence_limits(self):
        x = np.linspace(0, 1, 11)
        library_copulas = (
            LibIndependenceCopula(),
            LibFrankCopula(0),
            LibGumbelCopula(1),
            LibClaytonCopula(0),
            LibGaussianCopula(0),
        )

        for copula in library_copulas:
            with self.subTest(copula=type(copula).__name__):
                np.testing.assert_allclose(copula(x, 0.4), 0.4 * x)

    def test_explicit_and_library_samples_have_matching_dependence(self):
        cases = (
            (FrankCopula(-3.446), LibFrankCopula(-3.446)),
            (FrankCopula(3.446), LibFrankCopula(3.446)),
            (GumbelCopula(1.5411), LibGumbelCopula(1.5411)),
            (ClaytonCopula(1.0759), LibClaytonCopula(1.0759)),
            (GaussianCopula(-0.5176), LibGaussianCopula(-0.5176)),
            (GaussianCopula(0.5176), LibGaussianCopula(0.5176)),
        )

        for explicit, library in cases:
            with self.subTest(copula=type(explicit).__name__):
                explicit_sample = explicit.sample(20_000, np.random.default_rng(17))
                library_sample = library.sample(20_000, np.random.default_rng(17))

                explicit_rho = spearmanr(
                    explicit_sample[:, 0], explicit_sample[:, 1]
                ).statistic
                library_rho = spearmanr(
                    library_sample[:, 0], library_sample[:, 1]
                ).statistic
                target_rho = spearman_rho(explicit)

                self.assertAlmostEqual(explicit_rho, target_rho, delta=0.03)
                self.assertAlmostEqual(library_rho, target_rho, delta=0.03)
                self.assertAlmostEqual(explicit_rho, library_rho, delta=0.03)

                for sample in (explicit_sample, library_sample):
                    np.testing.assert_allclose(sample.mean(axis=0), 0.5, atol=0.01)
                    np.testing.assert_allclose(
                        sample.var(axis=0), 1 / 12, atol=0.005
                    )
