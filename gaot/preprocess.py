"""Turn the 46 GB CGNS tree into a compact cache the trainer can hold in memory.

One case reads in ~18 ms and the four target fields are all we keep, so the whole
dataset compresses to ~1.2 GB of fp16 fields plus ~0.8 GB of per-geometry geometry.
That fits on the GPU, which is what lets training run without a dataloader and score
every point of every case instead of a subsample.

The mesh is shared by a geometry's three operating cases (the O-grid is body-aligned and
AoA enters only through the freestream), so body-fitted features are computed 2000 times,
not 6000.

Layout under ``cache/`` - one set per regime, since FT and NLF have different wrap
resolutions (292 vs 304):

===========================  ===========================================================
``fields_{R}.npy``           (n_case, n_cell, 4) fp16 - Mach, Cp, Pressure, Temperature
``coords_{R}.npy``           (n_geom, n_cell, 2) fp32 - raw cell centres
``bodyfit_{R}.npy``          (n_geom, n_cell, 4) fp16 - eta, s, s_arc, log1p(curvature)
``surfdesc_{R}.npy``         (n_geom, 256, 2)    fp32 - canonical shape descriptor
``index.npz``                per-case and per-geometry tables (see :func:`load_index`)
===========================  ===========================================================
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_helpers.core import (  # noqa: E402
    first_dataset,
    load_geometry_coefficients,
    read_manifest,
)
from gaot.bodyfit import bodyfit, surface_descriptor  # noqa: E402

REGIMES = ("FT", "NLF")
TARGETS = ("Mach", "CoefPressure", "Pressure", "Temperature")
N_DESCRIPTOR = 256


def _read_case(path: Path):
    """Cell centres and the four target fields for one CGNS file."""
    import pyvista as pv

    grid = first_dataset(pv.read(path))
    fields = np.stack([np.asarray(grid.cell_data[k]) for k in TARGETS], axis=1)
    return grid.cell_centers().points[:, :2], fields


def build_cache(
    data_root: str | Path,
    cache_dir: str | Path = "cache",
    limit_geometries: int | None = None,
    verbose: bool = True,
) -> None:
    """Populate ``cache_dir``.  Safe to re-run; existing files are overwritten."""
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(data_root)
    codes = load_geometry_coefficients(data_root)

    index: dict[str, np.ndarray] = {}
    t_start = time.time()

    for regime in REGIMES:
        subset = [r for r in rows if r["regime"] == regime]
        geom_ids = sorted({r["airfoil_id"] for r in subset})
        if limit_geometries:
            geom_ids = geom_ids[:limit_geometries]
            subset = [r for r in subset if r["airfoil_id"] in set(geom_ids)]
        slot = {gid: i for i, gid in enumerate(geom_ids)}
        subset.sort(key=lambda r: (slot[r["airfoil_id"]], r["case_id"]))

        # probe one case for the cell count
        n_cell = len(_read_case(data_root / subset[0]["subset_cgns_path"])[1])
        n_geom, n_case = len(geom_ids), len(subset)
        if verbose:
            print(f"[{regime}] {n_geom} geometries, {n_case} cases, {n_cell} cells")

        def _mm(name, shape, dtype):
            return np.lib.format.open_memmap(
                cache_dir / f"{name}_{regime}.npy", mode="w+", dtype=dtype, shape=shape
            )

        fields = _mm("fields", (n_case, n_cell, 4), np.float16)
        coords = _mm("coords", (n_geom, n_cell, 2), np.float32)
        bfeat = _mm("bodyfit", (n_geom, n_cell, 4), np.float16)
        sdesc = _mm("surfdesc", (n_geom, N_DESCRIPTOR, 2), np.float32)

        case_geom = np.zeros(n_case, np.int32)
        case_cond = np.zeros((n_case, 3), np.float64)  # mach, aoa, reynolds
        case_id = np.zeros(n_case, np.int32)
        geom_code = np.zeros((n_geom, 30), np.float32)
        geom_aid = np.zeros(n_geom, np.int32)
        fast_path = np.zeros(n_geom, bool)

        seen: set[int] = set()
        for i, row in enumerate(subset):
            gi = slot[row["airfoil_id"]]
            xy, f = _read_case(data_root / row["subset_cgns_path"])
            fields[i] = f.astype(np.float16)
            case_geom[i] = gi
            case_cond[i] = (row["mach"], row["aoa"], row["reynolds"])
            case_id[i] = row["case_id"]

            if gi not in seen:  # first case of this geometry carries the mesh
                seen.add(gi)
                bf = bodyfit(xy)
                coords[gi] = xy.astype(np.float32)
                bfeat[gi] = np.stack(
                    [bf["eta"], bf["s"], bf["s_arc"], np.log1p(bf["curvature"])], axis=1
                ).astype(np.float16)
                sdesc[gi] = surface_descriptor(bf["surface"], N_DESCRIPTOR)
                fast_path[gi] = bf["fast_path"]
                geom_aid[gi] = row["airfoil_id"]
                code = codes[(regime, row["airfoil_id"])]
                geom_code[gi, : len(code)] = code  # zero-padded exactly as the evaluator does

            if verbose and (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n_case}  ({time.time() - t_start:.0f}s)", flush=True)

        for m in (fields, coords, bfeat, sdesc):
            m.flush()
        index.update(
            {
                f"case_geom_{regime}": case_geom,
                f"case_cond_{regime}": case_cond,
                f"case_id_{regime}": case_id,
                f"geom_code_{regime}": geom_code,
                f"geom_aid_{regime}": geom_aid,
                f"fast_path_{regime}": fast_path,
            }
        )

    np.savez(cache_dir / "index.npz", **index)
    if verbose:
        fast = np.concatenate([index[f"fast_path_{r}"] for r in REGIMES])
        print(
            f"done in {time.time() - t_start:.0f}s; "
            f"structured fast path used for {fast.sum()}/{len(fast)} geometries"
        )


def load_index(cache_dir: str | Path = "cache") -> dict[str, np.ndarray]:
    """Load the per-case / per-geometry tables written by :func:`build_cache`."""
    with np.load(Path(cache_dir) / "index.npz") as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="airfoil_challenge_dataset")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--limit-geometries", type=int, default=None)
    args = ap.parse_args()
    build_cache(args.data_root, args.cache_dir, args.limit_geometries)
