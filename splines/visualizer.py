import pickle
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_rgba

from .base import validate_cell_indices


# Working directory for the background render subprocess (see
# _spawn_background), so `from splines.visualizer import _render`
# resolves regardless of the caller's own working directory (e.g. a
# notebook kernel running from workbooks/).
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)

# Surface appearance
_SURFACE_LIGHTEN = 0.1
_SURFACE_ALPHA = 0.95
_MESH_LINEWIDTH = 1.5
_CELL_BORDER_LINEWIDTH = 0.5
_POINT_LINEWIDTH = 1
_POINT_Z_PADDING = 0.1


@dataclass
class RenderSpec:
    """Everything needed to draw one spline_plot figure.

    Kept as a single object (rather than a positional-argument list) so it
    can be passed to _render, handed to _spawn_background, and pickled for
    the background process without restating its fields three times.
    """

    mesh_x: Any
    mesh_y: Any
    mesh_z: Any
    resolution: int
    title: str
    view: Any
    popout: bool
    point: Any
    point_color: Any
    cell: Any
    cell_color: Any


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def _complementary_color(rgb):
    """Return the fully saturated color at hue + 180 degrees from rgb."""
    hue, _, _ = rgb_to_hsv(rgb[:3])
    return hsv_to_rgb(((hue + 0.5) % 1.0, 1.0, 1.0))


def _surface_rgb(norm_z):
    """Map normalized z value(s) to the lightened viridis surface color."""
    rgb = np.asarray(plt.cm.viridis(norm_z))
    rgb[..., :3] = rgb[..., :3] * (1 - _SURFACE_LIGHTEN) + _SURFACE_LIGHTEN
    return rgb


def _resolve_color(color, local_rgb):
    """Return color as-is, unless it's "auto", which is resolved from local_rgb."""
    if color == "auto":
        return _complementary_color(local_rgb)
    return color


# ---------------------------------------------------------------------------
# Mesh geometry helpers
# ---------------------------------------------------------------------------

def _cell_slices(i, j, resolution):
    """Index slices for a cell's fill region and its (inclusive) border."""
    i_slice = slice(i * resolution, (i + 1) * resolution)
    j_slice = slice(j * resolution, (j + 1) * resolution)
    i_bound = slice(i * resolution, (i + 1) * resolution + 1)
    j_bound = slice(j * resolution, (j + 1) * resolution + 1)
    return i_slice, j_slice, i_bound, j_bound


def _enable_scroll_zoom(axis, zoom_factor=0.9):
    """Let the mouse wheel zoom a 3D axis in/out around its current center."""

    def on_scroll(event):
        if event.inaxes != axis:
            return

        factor = zoom_factor if event.button == "up" else 1.0 / zoom_factor

        for get_lim, set_lim in (
            (axis.get_xlim3d, axis.set_xlim3d),
            (axis.get_ylim3d, axis.set_ylim3d),
            (axis.get_zlim3d, axis.set_zlim3d),
        ):
            low, high = get_lim()
            center = (low + high) / 2
            half_range = (high - low) / 2 * factor
            set_lim(center - half_range, center + half_range)

        axis.figure.canvas.draw_idle()

    axis.figure.canvas.mpl_connect("scroll_event", on_scroll)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render(spec):
    """Build and show the figure described by a RenderSpec."""
    original_backend = plt.get_backend() if spec.popout else None
    if spec.popout:
        plt.switch_backend("QtAgg")

    fig = plt.figure(figsize=(8, 6))
    axis = fig.add_subplot(projection="3d")
    axis.computed_zorder = False

    norm = plt.Normalize(np.min(spec.mesh_z), np.max(spec.mesh_z))
    facecolors = _surface_rgb(norm(spec.mesh_z))

    if spec.cell is not None:
        i, j = spec.cell
        i_slice, j_slice, i_bound, j_bound = _cell_slices(i, j, spec.resolution)
        local_rgb = facecolors[i_slice, j_slice].mean(axis=(0, 1))
        cell_color = _resolve_color(spec.cell_color, local_rgb)
        facecolors[i_slice, j_slice] = to_rgba(cell_color)

    axis.plot_surface(
        spec.mesh_x,
        spec.mesh_y,
        spec.mesh_z,
        facecolors=facecolors,
        shade=False,
        alpha=_SURFACE_ALPHA,
        linewidth=0,
        antialiased=True,
        zorder=1,
    )

    axis.plot_wireframe(
        spec.mesh_x,
        spec.mesh_y,
        spec.mesh_z,
        color="black",
        linewidth=_MESH_LINEWIDTH,
        rstride=spec.resolution,
        cstride=spec.resolution,
        zorder=2,
    )

    if spec.cell is not None:
        axis.plot_wireframe(
            spec.mesh_x[i_bound, j_bound],
            spec.mesh_y[i_bound, j_bound],
            spec.mesh_z[i_bound, j_bound],
            color="black",
            linewidth=_CELL_BORDER_LINEWIDTH,
            zorder=3,
        )

    if spec.point is not None:
        x, y, z = spec.point
        z_range = np.ptp(spec.mesh_z)
        z_below = min(np.min(spec.mesh_z), z) - _POINT_Z_PADDING * z_range
        z_above = max(np.max(spec.mesh_z), z) + _POINT_Z_PADDING * z_range

        local_rgb = _surface_rgb(norm(z))
        point_color = _resolve_color(spec.point_color, local_rgb)

        axis.plot(
            [x, x],
            [y, y],
            [z_below, z_above],
            color=point_color,
            linestyle="--",
            linewidth=_POINT_LINEWIDTH,
            zorder=4,
        )

    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("Spline value")
    axis.set_title(spec.title)

    if spec.view:
        elev, azim = spec.view
        axis.view_init(elev=elev, azim=azim)

    _enable_scroll_zoom(axis)

    plt.show()

    if spec.popout:
        plt.switch_backend(original_backend)


# Loads the pickled RenderSpec and calls _render in a standalone process.
_BACKGROUND_RUNNER = (
    "import pickle, sys, os; "
    "spec = pickle.load(open(sys.argv[1], 'rb')); "
    "os.remove(sys.argv[1]); "
    "from splines.visualizer import _render; "
    "_render(spec)"
)


def _spawn_background(spec):
    # subprocess.Popen, not multiprocessing: multiprocessing re-imports the
    # parent's __main__ on Windows, which breaks under Jupyter's launcher.
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as handle:
        pickle.dump(spec, handle)
        payload_path = handle.name

    process = subprocess.Popen(
        [sys.executable, "-c", _BACKGROUND_RUNNER, payload_path],
        cwd=_PROJECT_ROOT,
        stderr=subprocess.PIPE,
        text=True,
    )

    # A crash surfaces almost immediately; a working plot is still running
    # after this brief wait, blocked in its own event loop.
    try:
        _, stderr = process.communicate(timeout=1.0)
        if process.returncode != 0:
            print(stderr, file=sys.stderr, end="")
            raise RuntimeError(
                "spline_plot's background process failed; see traceback above"
            )
    except subprocess.TimeoutExpired:
        pass


def spline_plot(
    spline,
    *,
    title=None,
    resolution=10,
    point=None,
    point_color="red",
    cell=None,
    cell_color="white",
    popout=True,
    view=None,
):
    """Plot a spline surface as its cell mesh.

    Requires: spline.
    Optional:
    title: defaults to the spline's class name.
    resolution: sample points per cell, default 10 (mesh lines stay at
    spline.n + 1; higher values just smooth the curve).
    point: (x, y) to mark with a dashed line through the surface.
    cell: (i, j) to highlight, True automatically highlights cell containing point.
    point_color/cell_color: "auto" picks the color complementary to the
    surface at that spot.
    See possible colors: https://matplotlib.org/stable/tutorials/colors/colors.html
    view: (elev, azim) camera angle.
    popout: if True (default), render in a separate non-blocking window;
    if False, render inline and block until closed.
    """
    if resolution is None or resolution is False:
        resolution = 10

    if not isinstance(resolution, (int, np.integer)) or resolution < 1:
        raise ValueError("resolution must be a positive integer")

    if title is None or title is False:
        title = type(spline).__name__

    if cell_color is None or cell_color is False:
        cell_color = "w"

    mesh_points = np.linspace(0.0, 1.0, resolution * spline.n + 1)
    mesh_x, mesh_y = np.meshgrid(
        mesh_points,
        mesh_points,
        indexing="ij",
    )
    mesh_z = spline(mesh_x, mesh_y)

    if point is False:
        point = None

    point_xyz = None
    if point is not None:
        x, y = point
        point_xyz = (x, y, spline(x, y))

    if cell is False:
        cell = None
    elif cell is True:
        if point is None:
            raise ValueError("cell=True requires point to be set")
        cell = spline.cell_indices(x, y)

    if cell is not None:
        validate_cell_indices(cell[0], cell[1], spline.n)

    spec = RenderSpec(
        mesh_x=mesh_x,
        mesh_y=mesh_y,
        mesh_z=mesh_z,
        resolution=resolution,
        title=title,
        view=view,
        popout=popout,
        point=point_xyz,
        point_color=point_color,
        cell=cell,
        cell_color=cell_color,
    )

    if popout:
        _spawn_background(spec)
    else:
        _render(spec)
