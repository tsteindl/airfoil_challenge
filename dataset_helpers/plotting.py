"""Plotting helpers for airfoil challenge CGNS fields."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

FIELD_STYLE = {
    "CoefPressure": {"label": r"$C_p$", "cmap": "RdBu_r", "center": 0.0},
    "Mach": {"label": "Mach number", "cmap": "viridis"},
    "VelocityMagnitude": {"label": r"$|\mathbf{u}|$", "cmap": "magma"},
    "Density": {"label": r"$\rho$ (nondim.)", "cmap": "cividis"},
    "Pressure": {"label": "Pressure (nondim.)", "cmap": "plasma"},
    "Temperature": {"label": "Temperature (nondim.)", "cmap": "inferno"},
    "TurbulentSANuTilde": {"label": r"$\tilde{\nu}_{SA}$", "cmap": "YlGnBu"},
    "ViscosityEddy": {"label": r"$\mu_t$", "cmap": "YlGnBu"},
    "ViscosityEddyRatio": {"label": r"$\mu_t / \mu$", "cmap": "YlGnBu"},
}


def field_style(field: str) -> dict[str, Any]:
    """Return plotting metadata for a CGNS field name."""
    return FIELD_STYLE.get(field, {"label": field, "cmap": "viridis"})


def cell_xy_and_values(
    grid: Any, field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cell-center x/y coordinates and scalar values for a field."""
    centers = grid.cell_centers().points
    if field == "VelocityMagnitude":
        values = np.linalg.norm(np.asarray(grid.cell_data["Velocity"]), axis=1)
    else:
        values = np.asarray(grid.cell_data[field])
        if values.ndim == 2:
            values = np.linalg.norm(values, axis=1)
    return centers[:, 0], centers[:, 1], values


def clipped_mask(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    zoom: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Return finite-value mask, optionally clipped to xmin/xmax/ymin/ymax."""
    mask = np.isfinite(values)
    if zoom is not None:
        xmin, xmax, ymin, ymax = zoom
        mask &= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    return mask


def robust_limits(
    values: np.ndarray,
    center: float | None = None,
    q: tuple[float, float] = (1, 99),
) -> tuple[float, float, Any | None]:
    """Return percentile color limits and optional centered normalization."""
    TwoSlopeNorm = importlib.import_module("matplotlib.colors").TwoSlopeNorm
    limits = np.asarray(np.nanpercentile(values, q), dtype=float)
    vmin = float(limits[0])
    vmax = float(limits[1])
    if center is not None and vmin < center < vmax:
        radius = max(abs(vmin - center), abs(vmax - center))
        return (
            center - radius,
            center + radius,
            TwoSlopeNorm(vcenter=center, vmin=center - radius, vmax=center + radius),
        )
    return vmin, vmax, None


def add_mesh_edges(
    ax: Any,
    grid: Any,
    zoom: tuple[float, float, float, float] | None = None,
    color: str = "0.05",
    linewidth: float = 0.18,
    alpha: float = 0.22,
    max_segments: int = 45000,
) -> None:
    """Overlay mesh edges on a Matplotlib axis."""
    LineCollection = importlib.import_module("matplotlib.collections").LineCollection
    edges = grid.extract_all_edges()
    pts = np.asarray(edges.points)
    lines = np.asarray(edges.lines)
    segments = []
    i = 0
    while i < len(lines):
        n = int(lines[i])
        ids = lines[i + 1 : i + 1 + n]
        i += n + 1
        if n < 2:
            continue
        xy = pts[ids, :2]
        if zoom is not None:
            xmin, xmax, ymin, ymax = zoom
            inside = (
                (xy[:, 0] >= xmin)
                & (xy[:, 0] <= xmax)
                & (xy[:, 1] >= ymin)
                & (xy[:, 1] <= ymax)
            ).any()
            if not inside:
                continue
        segments.append(xy)
        if len(segments) >= max_segments:
            break
    ax.add_collection(
        LineCollection(
            segments, colors=color, linewidths=linewidth, alpha=alpha, zorder=3
        )
    )


def plot_structured_sim_field(
    grid: Any,
    field: str = "Mach",
    ax: Any | None = None,
    zoom: tuple[float, float, float, float] | None = (-2, 3, -2, 2),
    mesh: bool = False,
    robust: bool = True,
    mesh_color: str = "0.15",
    mesh_linewidth: float = 0.04,
    mesh_alpha: float = 0.28,
    color_values: np.ndarray | None = None,
    airfoil_xy: tuple[np.ndarray, np.ndarray] | None = None,
    fill_airfoil: bool = True,
) -> Any:
    """Plot a StructuredGrid cell field using the grid's native quad topology.

    This avoids Delaunay triangulation artifacts in close-up mesh plots.
    It assumes the UniFoil CGNS grids have dimensions ``(ni, 2, nk)`` so the
    physical 2D O-grid lies in the first and third logical directions.
    """
    plt = importlib.import_module("matplotlib.pyplot")
    if ax is None:
        _, plot_ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    else:
        plot_ax = ax
    style = field_style(field)
    dims = tuple(int(d) for d in grid.dimensions)
    if len(dims) != 3 or dims[1] != 2:
        raise ValueError(
            f"Expected UniFoil StructuredGrid dimensions (ni, 2, nk), got {dims}"
        )
    ni, _, nk = dims
    points = np.asarray(grid.points).reshape((ni, 2, nk, 3), order="F")
    xcorn = points[:, 0, :, 0]
    ycorn = points[:, 0, :, 1]
    if field == "VelocityMagnitude":
        values = np.linalg.norm(np.asarray(grid.cell_data["Velocity"]), axis=1)
    else:
        values = np.asarray(grid.cell_data[field])
        if values.ndim == 2:
            values = np.linalg.norm(values, axis=1)
    cell_values = values.reshape((ni - 1, 1, nk - 1), order="F")[:, 0, :]
    vmin = vmax = norm = None
    if robust:
        value_source = cell_values if color_values is None else np.asarray(color_values)
        value_mask = np.isfinite(value_source)
        if zoom is not None:
            xmin, xmax, ymin, ymax = zoom
            cx = 0.25 * (
                xcorn[:-1, :-1] + xcorn[1:, :-1] + xcorn[:-1, 1:] + xcorn[1:, 1:]
            )
            cy = 0.25 * (
                ycorn[:-1, :-1] + ycorn[1:, :-1] + ycorn[:-1, 1:] + ycorn[1:, 1:]
            )
            if color_values is None:
                value_mask &= (cx >= xmin) & (cx <= xmax) & (cy >= ymin) & (cy <= ymax)
        if np.any(value_mask):
            vmin, vmax, norm = robust_limits(
                value_source[value_mask], center=style.get("center")
            )
    kwargs = {"cmap": style["cmap"], "shading": "flat", "rasterized": True}
    if mesh:
        to_rgba = importlib.import_module("matplotlib.colors").to_rgba
        kwargs.update(
            edgecolors=to_rgba(mesh_color, mesh_alpha), linewidth=mesh_linewidth
        )
    if norm is not None:
        kwargs["norm"] = norm
    else:
        kwargs.update(vmin=vmin, vmax=vmax)
    artist = plot_ax.pcolormesh(xcorn, ycorn, cell_values, **kwargs)
    if airfoil_xy is not None and fill_airfoil:
        ax_af, ay_af = airfoil_xy
        plot_ax.fill(
            ax_af, ay_af, facecolor="white", edgecolor="black", linewidth=1.0, zorder=10
        )
    if zoom is not None:
        xmin, xmax, ymin, ymax = zoom
        plot_ax.set_xlim(xmin, xmax)
        plot_ax.set_ylim(ymin, ymax)
    plot_ax.set_aspect("equal", adjustable="box")
    plot_ax.set_xlabel("x / chord")
    plot_ax.set_ylabel("y / chord")
    plot_ax.set_title(style["label"])
    plot_ax.grid(False)
    return artist


def plot_sim_field(
    grid: Any,
    field: str = "Mach",
    ax: Any | None = None,
    zoom: tuple[float, float, float, float] | None = (-2, 3, -2, 2),
    levels: int = 80,
    mesh: bool = False,
    robust: bool = True,
    airfoil_xy: tuple[np.ndarray, np.ndarray] | None = None,
    mask_airfoil: bool = True,
    fill_airfoil: bool = True,
    max_triangle_edge: float | None = None,
) -> Any:
    """Plot one cell-centered scalar field using triangular filled contours.

    If ``airfoil_xy`` is provided, triangles with centroids inside the airfoil
    polygon are masked and the solid airfoil is drawn over the contour. This
    prevents Matplotlib's unstructured triangulation from visually filling the
    airfoil interior with nonphysical interpolated colors.

    ``max_triangle_edge`` can be used for close-up plots to mask Delaunay
    triangles that span gaps in the clipped cell-center cloud. This avoids
    nonphysical contour patches near the trailing edge or wake cut.
    """
    plt = importlib.import_module("matplotlib.pyplot")
    mtri = importlib.import_module("matplotlib.tri")
    if ax is None:
        _, plot_ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    else:
        plot_ax = ax
    style = field_style(field)
    x, y, values = cell_xy_and_values(grid, field)
    mask = clipped_mask(x, y, values, zoom)
    xm, ym, vm = x[mask], y[mask], values[mask]
    vmin = vmax = norm = None
    if robust and len(vm):
        vmin, vmax, norm = robust_limits(vm, center=style.get("center"))
    tri = mtri.Triangulation(xm, ym)
    triangle_mask = np.zeros(len(tri.triangles), dtype=bool)
    if max_triangle_edge is not None and len(tri.triangles):
        pts = np.column_stack([xm, ym])
        triangles = tri.triangles
        edge_lengths = np.stack(
            [
                np.linalg.norm(pts[triangles[:, 0]] - pts[triangles[:, 1]], axis=1),
                np.linalg.norm(pts[triangles[:, 1]] - pts[triangles[:, 2]], axis=1),
                np.linalg.norm(pts[triangles[:, 2]] - pts[triangles[:, 0]], axis=1),
            ],
            axis=1,
        )
        triangle_mask |= edge_lengths.max(axis=1) > max_triangle_edge
    if airfoil_xy is not None and mask_airfoil and len(tri.triangles):
        Path = importlib.import_module("matplotlib.path").Path
        ax_af, ay_af = airfoil_xy
        polygon = np.column_stack([ax_af, ay_af])
        centroids = np.column_stack(
            [xm[tri.triangles].mean(axis=1), ym[tri.triangles].mean(axis=1)]
        )
        triangle_mask |= Path(polygon).contains_points(centroids)
    if len(triangle_mask):
        tri.set_mask(triangle_mask)
    if norm is not None:
        artist = plot_ax.tricontourf(
            tri, vm, levels=levels, cmap=style["cmap"], norm=norm, extend="both"
        )
    else:
        artist = plot_ax.tricontourf(
            tri,
            vm,
            levels=levels,
            cmap=style["cmap"],
            vmin=vmin,
            vmax=vmax,
            extend="both",
        )
    if mesh:
        add_mesh_edges(plot_ax, grid, zoom=zoom)
    if airfoil_xy is not None and fill_airfoil:
        ax_af, ay_af = airfoil_xy
        plot_ax.fill(
            ax_af, ay_af, facecolor="white", edgecolor="black", linewidth=1.0, zorder=10
        )
    if zoom is not None:
        xmin, xmax, ymin, ymax = zoom
        plot_ax.set_xlim(xmin, xmax)
        plot_ax.set_ylim(ymin, ymax)
    plot_ax.set_aspect("equal", adjustable="box")
    plot_ax.set_xlabel("x / chord")
    plot_ax.set_ylabel("y / chord")
    plot_ax.set_title(style["label"])
    plot_ax.grid(False)
    return artist
