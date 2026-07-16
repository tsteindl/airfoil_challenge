"""Dataset loading helpers for the airfoil challenge subset."""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATA_ROOT = Path("/local00/bioinf/volkmann/airfoil_challenge_dataset")


def load_metadata(data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    """Load dataset-level metadata.json."""
    data_root = Path(data_root)
    with (data_root / "metadata.json").open() as f:
        return json.load(f)


def read_manifest(data_root: str | Path = DEFAULT_DATA_ROOT) -> list[dict[str, Any]]:
    """Load manifest.csv and cast numeric columns."""
    data_root = Path(data_root)
    with (data_root / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["airfoil_id"] = int(row["airfoil_id"])
        row["case_id"] = int(row["case_id"])
        row["mach"] = float(row["mach"])
        row["aoa"] = float(row["aoa"])
        row["reynolds"] = float(row["reynolds"])
        row["cl"] = float(row["cl"])
        row["cd"] = float(row["cd"])
    return rows


def case_path(row: dict[str, Any], data_root: str | Path = DEFAULT_DATA_ROOT) -> Path:
    """Return the subset CGNS path for a manifest row."""
    return Path(data_root) / row["subset_cgns_path"]


def first_dataset(mesh: Any) -> Any | None:
    """Return the first concrete PyVista dataset from a possible MultiBlock."""
    pv = importlib.import_module("pyvista")

    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                found = first_dataset(block)
                if found is not None:
                    return found
        return None
    return mesh


def load_simulation_from_path(
    path: str | Path,
    *,
    data_root: str | Path | None = DEFAULT_DATA_ROOT,
    verbose: bool = True,
) -> Any:
    """Read one extracted CGNS solution file with PyVista."""
    pv = importlib.import_module("pyvista")

    path = Path(path)
    grid = first_dataset(pv.read(path))
    if grid is None:
        raise ValueError(f"No dataset found in {path}")
    if verbose:
        if data_root is not None:
            try:
                label = path.relative_to(Path(data_root))
            except ValueError:
                label = path
        else:
            label = path
        print("Loaded:", label)
        print(
            "  grid:",
            type(grid).__name__,
            "points=",
            grid.n_points,
            "cells=",
            grid.n_cells,
        )
        print("  cell fields:", list(grid.cell_data.keys()))
    return grid


def load_geometry_manifest(
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> list[dict[str, Any]]:
    """Load geometry_manifest.csv and cast numeric columns."""
    data_root = Path(data_root)
    with (data_root / "geometry_manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["airfoil_id"] = int(row["airfoil_id"])
        row["n_points_in_dat"] = int(row["n_points_in_dat"])
        row["bytes"] = int(row["bytes"])
    return rows


def geometry_row_lookup(
    geometry_rows: list[dict[str, Any]],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Map (regime, airfoil_id) to a geometry_manifest.csv row."""
    return {(row["regime"], int(row["airfoil_id"])): row for row in geometry_rows}


def geometry_path_for_case(
    case_row: dict[str, Any],
    geometry_rows: list[dict[str, Any]],
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> Path:
    """Return the selected airfoil .dat file path for a manifest case row."""
    lookup = geometry_row_lookup(geometry_rows)
    geometry_row = lookup[(case_row["regime"], int(case_row["airfoil_id"]))]
    return Path(data_root) / geometry_row["geometry_path"]


def read_airfoil_dat(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an airfoil .dat file whose columns are point_index, x, y."""
    arr = np.loadtxt(path)
    return arr[:, 1], arr[:, 2]


def airfoil_xy_for_case(
    case_row: dict[str, Any],
    geometry_rows: list[dict[str, Any]],
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> tuple[np.ndarray, np.ndarray]:
    """Read selected airfoil surface coordinates for a manifest case row."""
    return read_airfoil_dat(geometry_path_for_case(case_row, geometry_rows, data_root))


def evenly_spaced_rows(rows: list[dict[str, Any]], n: int = 10) -> list[dict[str, Any]]:
    """Pick approximately evenly spaced rows from an already sorted row list."""
    if len(rows) <= n:
        return rows
    idx = np.linspace(0, len(rows) - 1, n).round().astype(int)
    return [rows[i] for i in idx]


def load_geometry_coefficients(
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[tuple[str, int], np.ndarray]:
    """Load selected modal coefficients from geometry_coefficients.csv."""
    data_root = Path(data_root)
    with (data_root / "geometry_coefficients.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[tuple[str, int], np.ndarray] = {}
    for row in rows:
        regime = row["regime"]
        airfoil_id = int(row["airfoil_id"])
        n = int(row["coefficient_count"])
        coefs = np.array([float(row[f"coef_{i:02d}"]) for i in range(n)], dtype=float)
        out[(regime, airfoil_id)] = coefs
    return out


def modal_code(
    geometry_codes: dict[tuple[str, int], np.ndarray],
    regime: str,
    airfoil_id: int,
) -> np.ndarray:
    """Return one selected geometry modal coefficient vector."""
    return geometry_codes[(regime, int(airfoil_id))]


def representative_case(rows: list[dict[str, Any]], regime: str) -> dict[str, Any]:
    """Choose a deterministic representative case near median Mach/AoA/log10(Re)."""
    subset = [r for r in rows if r["regime"] == regime]
    mach_med = np.median([r["mach"] for r in subset])
    aoa_med = np.median([r["aoa"] for r in subset])
    logre_med = np.median([np.log10(r["reynolds"]) for r in subset])

    def score(row: dict[str, Any]) -> float:
        return float(
            abs(row["mach"] - mach_med)
            + abs(row["aoa"] - aoa_med) / 10.0
            + abs(np.log10(row["reynolds"]) - logre_med)
            + row["airfoil_id"] * 1e-12
            + row["case_id"] * 1e-15
        )

    return min(subset, key=score)
