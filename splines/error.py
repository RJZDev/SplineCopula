"""Error metrics for comparing a spline approximation against a known function."""

import numpy as np


def approx_error(spline, truth, resolution=None, multiplier=10):
    """Compare a spline approximation against a known function.

    The spline and true function are evaluated on a uniform grid over [0, 1]^2.

    If resolution is not specified, the evaluation grid uses
    multiplier * spline.n + 1 points per axis.

    Returns the mean absolute error, maximum absolute error, and
    root-mean-square error.
    """
    if resolution is None:
        resolution = multiplier * spline.n + 1
    elif not isinstance(resolution, (int, np.integer)) or resolution < 1:
        raise ValueError("resolution must be a positive integer")

    points = np.linspace(0.0, 1.0, resolution)
    x, y = np.meshgrid(points, points, indexing="ij")

    estimate = np.asarray(spline(x, y), dtype=float)
    exact = np.asarray(truth(x, y), dtype=float)

    difference = estimate - exact
    absolute_error = np.abs(difference)

    return {
        "number_points_sampled": x.size,
        "mean_absolute_error": float(absolute_error.mean()),
        "max_absolute_error": float(absolute_error.max()),
        "rmse": float(np.sqrt(np.mean(difference**2))),
    }