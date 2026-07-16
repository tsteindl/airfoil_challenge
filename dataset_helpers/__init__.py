"""Helpers for the airfoil challenge dataset notebook."""

from __future__ import annotations

import importlib
from typing import Any

_CORE_NAMES = {
    "airfoil_xy_for_case",
    "case_path",
    "evenly_spaced_rows",
    "first_dataset",
    "geometry_path_for_case",
    "geometry_row_lookup",
    "load_geometry_coefficients",
    "load_geometry_manifest",
    "load_metadata",
    "load_simulation_from_path",
    "modal_code",
    "read_airfoil_dat",
    "read_manifest",
    "representative_case",
}

_PLOTTING_NAMES = {
    "FIELD_STYLE",
    "add_mesh_edges",
    "cell_xy_and_values",
    "clipped_mask",
    "field_style",
    "plot_sim_field",
    "plot_structured_sim_field",
    "robust_limits",
}


def __getattr__(name: str) -> Any:
    """Lazily expose helpers without importing plotting/PyVista until needed."""
    if name in _CORE_NAMES:
        return getattr(importlib.import_module("dataset_helpers.core"), name)
    if name in _PLOTTING_NAMES:
        return getattr(importlib.import_module("dataset_helpers.plotting"), name)
    raise AttributeError(name)
