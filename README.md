# Copula spline estimation

## Requirements

```text
py -m pip install -r requirements.txt
```

## copula/

- `explicit.py`: Frank, Gumbel, Clayton, Gaussian, and Independence copulas, implemented directly (CDF + sampling).
- `library.py`: same copulas, same interface, backed by pyvinecopulib instead.
- `spearman.py`: converts a target Spearman's rho into the matching copula parameter.

## splines/

- `theta.py`: `ThetaGrid` — builds the `(n+1) x (n+1)` grid of values (from a function or from sample data) that both splines are constructed from.
- `base.py`: `SplineFunction` — shared base class for both spline types.
  - `spline(x, y, ...)`: evaluate at `x, y`. Accepts `point=(x, y)` instead of separate `x`/`y`. Accepts `i`/`j` or `cell=(i, j)` to force a specific cell instead of auto-detecting it. `point` and `x`/`y` (or `cell` and `i`/`j`) may be passed together if they agree; passing only one of a pair alongside the other form is rejected. `debug=True` prints the intermediate coefficients and terms used to compute the result.
  - `spline.cell_indices(x, y)`: returns the `(i, j)` cell containing `x, y`.
- `bilinear.py`: `BilinearSpline` — piecewise-linear spline, C0 continuous.
- `biquadratic.py`: `BiquadraticSpline` — piecewise-biquadratic quasi-interpolant, continuous second-order mixed derivatives.
- `visualizer.py`: `spline_plot(spline, ...)` — 3D surface plot of a spline, non-blocking popout window by default.
  - `title`: figure title, defaults to the spline's class name.
  - `resolution`: sample points per cell, default 10.
  - `point`: `(x, y)` to mark with a dashed vertical line through the surface. `point_color` sets its color (default `"red"`; `"auto"` picks the color complementary to the surface color at that point).
  - `cell`: `(i, j)` to highlight, or `True` to highlight the cell containing `point`. `cell_color` sets its fill (default `"white"`; `"auto"` picks the color complementary to the surface color under that cell). See [matplotlib's accepted color formats](https://matplotlib.org/stable/tutorials/colors/colors.html).
  - `view`: `(elev, azim)` camera angle.
  - `popout`: if `True` (default), render in a separate, non-blocking process; if `False`, render inline and block until the window closes.
- `error.py`: `approx_error(spline, truth, ...)` — mean/max absolute error and RMSE of a spline against a known function, on a dense grid.

## Workbooks

- `spline_example.ipynb`: scratch space for trying `spline_plot`/`approx_error` against arbitrary functions.
- `tables_1_4_nonparametric_spline_ase.ipynb`: ELBC vs. EQQ ASE comparisons, replicating the paper's tables.
- `tables_5_8_parametric_copula_fitting.ipynb`: parameter estimates and biases, replicating the paper's tables.

## Tests

```text
py -m unittest discover -s tests
```
