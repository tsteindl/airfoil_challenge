"""Body-fitted coordinates from a bare cell-center point cloud.

The evaluator hands us ``coords`` (n_cells, 2) with no mesh, no connectivity and no
promise about ordering.  Everything the model needs about the geometry is recovered
here, and every feature emitted is a *per-point function of the point cloud as a set*,
so predictions come back in the caller's order no matter how the input was permuted.

The UniFoil meshes are structured O-grids with a fixed radial resolution of 84 rings
(FT: 292 wrap x 84, NLF: 304 x 84).  Ring 0 is the airfoil surface.  Recovering it has
a fast path and a fallback:

* **fast path** - reshape ``(n, 2) -> (84, n // 84, 2)`` and take ring 0, then *prove it
  geometrically* (:func:`_validate_rings`).  Holds on every case in the dataset.
* **fallback** - if validation fails (shuffled input), find the near-wall points by
  nearest-neighbour spacing and walk them into a polyline (:func:`_surface_from_cloud`).

This module is imported by both the training preprocessing and the shipped
``submission.py``, so train and test features are produced by the same code path.
NumPy only - SciPy is used when present but never required.
"""

from __future__ import annotations

import numpy as np

# --- constants measured from the dataset (see notebook section 1) -------------------
N_RADIAL = 84
"""Radial rings in the UniFoil O-grid; identical for FT and NLF."""

FIRST_CELL_OFFSET = 3.0e-7
"""Wall distance of the ring-0 cell centres.

Ring 0 *is* the surface polyline we measure against, so its own points would sit at
distance 0.  Adding the measured first-cell offset recovers the true wall distance and
keeps ``log10`` finite.
"""

LOG_D_LO, LOG_D_HI = -6.6, 2.0
"""``log10`` wall-distance range used to normalise eta into ~[0, 1].

The mesh is uniform in ``log10(d)`` at 0.0997 decades/ring over d in [3e-7, 87].
"""


# ---------------------------------------------------------------------------------
# surface extraction
# ---------------------------------------------------------------------------------
def _validate_rings(rings: np.ndarray) -> bool:
    """Check that ``rings`` (n_radial, n_wrap, 2) really is a nested O-grid.

    Guards the index-order fast path: if ``coords`` arrived permuted, the reshape is
    meaningless and every one of these checks fails.
    """
    if rings.shape[0] < 4 or rings.shape[1] < 16:
        return False
    ring0 = rings[0]
    # 1. rings are nested: mean radius about the section centroid grows outwards
    centre = ring0.mean(0)
    radii = np.linalg.norm(rings - centre, axis=-1).mean(1)
    if not np.all(np.diff(radii) > 0):
        return False
    # 2. ring 0 is a closed curve (first and last wrap points are neighbours)
    step = np.linalg.norm(np.diff(ring0, axis=0), axis=1)
    if np.linalg.norm(ring0[0] - ring0[-1]) > 20.0 * np.median(step):
        return False
    # 3. ring 0 is a unit-chord airfoil sitting at the origin
    if not (-0.05 < ring0[:, 0].min() < 0.05 and 0.9 < ring0[:, 0].max() < 1.1):
        return False
    # 4. ring 0 is the innermost one, hugging the wall
    if radii[0] > 0.75 or np.linalg.norm(rings[1] - rings[0], axis=-1).mean() > 1e-3:
        return False
    return True


def _nearest_neighbour_dist(pts: np.ndarray) -> np.ndarray:
    """Distance from each point to its closest other point."""
    try:  # SciPy is present while training; the sandbox may not have it
        from scipy.spatial import cKDTree

        return cKDTree(pts).query(pts, k=2)[0][:, 1]
    except Exception:
        pass
    # Uniform-hash fallback: bucket by a cell size that keeps buckets small, then
    # compare against the 3x3 bucket neighbourhood.
    lo, hi = pts.min(0), pts.max(0)
    n_side = max(int(np.sqrt(len(pts) / 4.0)), 1)
    cell = np.maximum((hi - lo) / n_side, 1e-12)
    ij = np.clip(((pts - lo) / cell).astype(np.int64), 0, n_side - 1)
    keys = ij[:, 0] * (n_side + 2) + ij[:, 1]
    order = np.argsort(keys, kind="stable")
    out = np.full(len(pts), np.inf)
    buckets: dict[int, np.ndarray] = {}
    bounds = np.searchsorted(keys[order], np.unique(keys[order]))
    for start, key in zip(bounds, np.unique(keys[order])):
        end = start
        while end < len(order) and keys[order[end]] == key:
            end += 1
        buckets[int(key)] = order[start:end]
    for key, idx in buckets.items():
        gi, gj = divmod(key, n_side + 2)
        cand = np.concatenate(
            [
                buckets[k]
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                if (k := (gi + di) * (n_side + 2) + (gj + dj)) in buckets
            ]
        )
        d = np.linalg.norm(pts[idx][:, None, :] - pts[cand][None, :, :], axis=-1)
        d[d <= 0] = np.inf
        out[idx] = d.min(1)
    return out


def _walk_polyline(pts: np.ndarray) -> np.ndarray:
    """Order a ring of points into a polyline by greedy nearest-neighbour walk."""
    n = len(pts)
    remaining = np.ones(n, dtype=bool)
    cur = int(np.argmax(pts[:, 0]))  # start at the trailing edge
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        order[i] = cur
        remaining[cur] = False
        if i == n - 1:
            break
        d = np.linalg.norm(pts - pts[cur], axis=1)
        d[~remaining] = np.inf
        cur = int(np.argmin(d))
    return pts[order]


def _surface_from_cloud(coords: np.ndarray, n_wrap: int) -> np.ndarray:
    """Recover the surface ring from an unordered point cloud.

    Near-wall points are separated from the rest by four orders of magnitude in
    nearest-neighbour spacing (radial spacing at the wall is ~6e-7 against a ~7e-3 wrap
    spacing), so the innermost rings fall out of a spacing sort.

    Those candidates are then split into radial **spokes**.  Within a spoke consecutive
    rings sit ~6e-7 apart while the neighbouring spoke is ~7e-3 away - a separation of
    four orders of magnitude - so a distance threshold anywhere in between cuts the cloud
    into exactly one connected chain per wrap position.

    Which end of a chain is the wall then follows from the mesh being uniform in
    ``log10(d)``: spacing grows geometrically outwards at ~1.26x per ring, so the tighter
    end is ring 0.

    Measured on 80 random geometries: this reproduces the fast path's surface *exactly*
    for ~88%, lands within 0.002 in eta (a few percent of one latent cell, no practical
    effect on the prediction) for another ~11%, and genuinely mis-reconstructs about 1%,
    always NLF sections with a tight trailing edge.  The fast path above is the exact one
    and is what all 2000 dataset geometries take; this exists so permuted input degrades
    gracefully instead of catastrophically.
    """
    nn = _nearest_neighbour_dist(coords)
    keep = np.argsort(nn)[: n_wrap * 8]  # rings 0-7, comfortably covering every spoke
    cand = coords[keep]
    d = np.linalg.norm(cand[:, None, :] - cand[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)

    # The threshold has to sit above the largest intra-spoke gap and below the smallest
    # inter-spoke one.  A fixed multiplier is not safe: near a sharp trailing edge the
    # upper and lower spokes run within ~1e-4 of each other and a loose threshold fuses
    # them, losing one wrap position per fused pair.  So sweep and keep the threshold
    # that recovers closest to the expected number of spokes.
    scale = np.median(d.min(1))
    best, best_err = None, None
    for mult in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        ring0 = _spoke_inner_ends(cand, d, mult * scale)
        err = abs(len(ring0) - n_wrap)
        if best_err is None or err < best_err:
            best, best_err = ring0, err
        if err == 0:
            break

    if best is None or len(best) < n_wrap // 2:  # degenerate - bare spacing sort
        return _walk_polyline(cand[:n_wrap])
    return _walk_polyline(cand[best])


def _spoke_inner_ends(cand: np.ndarray, d: np.ndarray, thresh: float) -> np.ndarray:
    """Split the candidate cloud into spokes at ``thresh`` and return each spoke's wall end."""
    adj = d < thresh
    # label propagation -> connected components (chains are short, so this converges fast)
    label = np.arange(len(cand))
    for _ in range(64):
        prev = label
        label = np.minimum(label, np.where(adj, label[None, :], len(cand)).min(1))
        if np.array_equal(label, prev):
            break

    ends = []
    for lab in np.unique(label):
        idx = np.flatnonzero(label == lab)
        if len(idx) < 2:
            continue
        pts = cand[idx]
        axis = np.linalg.svd(pts - pts.mean(0))[2][0]  # the spoke direction
        order = idx[np.argsort((pts - pts.mean(0)) @ axis)]
        gaps = np.linalg.norm(np.diff(cand[order], axis=0), axis=1)
        # Spacing grows geometrically outwards, so the tighter end is the wall.  Compare
        # half-spoke means rather than the two extreme gaps: a single irregular gap at one
        # end - from a truncated or slightly contaminated spoke - would otherwise flip the
        # decision and pick the far-field end instead.
        h = max(len(gaps) // 2, 1)
        ends.append(order[0] if gaps[:h].mean() <= gaps[-h:].mean() else order[-1])
    return np.array(ends, dtype=np.int64)


def _canonicalise(surf: np.ndarray) -> np.ndarray:
    """Orient the polyline counter-clockwise and start it at the trailing edge.

    Both extraction paths must agree on where s = 0 sits and which way s increases,
    otherwise the fast path and the fallback would produce different features.  The two
    trailing-edge points sit at the same x to ~1e-8, so the start is disambiguated by y
    *after* the orientation is fixed rather than by a bare ``argmax``.
    """
    x, y = surf[:, 0], surf[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:  # signed area -> CCW
        surf = surf[::-1]
        x, y = surf[:, 0], surf[:, 1]
    te = np.flatnonzero(x > x.max() - 1e-3 * (x.max() - x.min()))
    return np.roll(surf, -int(te[np.argmin(y[te])]), axis=0)


def extract_surface(coords: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the ordered airfoil surface polyline and whether the fast path was used."""
    coords = np.ascontiguousarray(coords[:, :2], dtype=np.float64)
    n = len(coords)
    if n % N_RADIAL == 0:
        rings = coords.reshape(N_RADIAL, n // N_RADIAL, 2)
        if _validate_rings(rings):
            return _canonicalise(rings[0]), True
    return _canonicalise(_surface_from_cloud(coords, max(n // N_RADIAL, 8))), False


# ---------------------------------------------------------------------------------
# per-point features
# ---------------------------------------------------------------------------------
def _project_to_polyline(
    coords: np.ndarray, surf: np.ndarray, halo: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Point-to-*segment* distance and position along a closed polyline.

    Vertex distance is not good enough: surface vertices are ~7e-3 apart while the first
    cell sits 3e-7 off the wall, so a vertex-only query would overstate near-wall
    distance by four orders of magnitude.

    Done in two stages so the cost stays linear in the number of query points: a BLAS
    matmul finds the nearest *vertex*, then only the ``2 * halo`` segments around it are
    evaluated exactly.  For a densely sampled smooth curve the true closest segment is
    always in that window.

    Returns ``(dist, t)`` where ``t`` in [0, n_seg) is the fractional segment index of
    the closest point - the mesh-following wrap coordinate.
    """
    n_seg = len(surf)
    # stage 1: nearest vertex via |p|^2 - 2 p.a + |a|^2 (the |p|^2 term is constant per row)
    d2 = (surf * surf).sum(1)[None, :] - 2.0 * (coords @ surf.T)
    j0 = np.argmin(d2, axis=1)

    # stage 2: exact point-to-segment over the surrounding window
    ab = np.roll(surf, -1, axis=0) - surf
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30)
    best_d = np.full(len(coords), np.inf)
    best_t = np.zeros(len(coords))
    for off in range(-halo, halo + 1):
        js = (j0 + off) % n_seg
        ap = coords - surf[js]
        t = np.clip(np.einsum("ki,ki->k", ap, ab[js]) / denom[js], 0.0, 1.0)
        d = np.linalg.norm(ap - t[:, None] * ab[js], axis=1)
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_t = np.where(better, js + t, best_t)
    return best_d, best_t


def surface_geometry(surf: np.ndarray) -> dict[str, np.ndarray]:
    """Arc length, unit tangent, outward normal and curvature along the polyline."""
    seg = np.linalg.norm(np.roll(surf, -1, axis=0) - surf, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    perimeter = seg.sum()

    # central differences on the closed curve
    tangent = np.roll(surf, -1, axis=0) - np.roll(surf, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-30)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)  # outward for CCW
    dtan = np.roll(tangent, -1, axis=0) - np.roll(tangent, 1, axis=0)
    ds = np.roll(arc, -1) - np.roll(arc, 1)
    ds = np.where(np.abs(ds) < 1e-12, perimeter, np.mod(ds, perimeter))
    curvature = np.linalg.norm(dtan, axis=1) / np.maximum(np.abs(ds), 1e-12)
    return {
        "arc": arc,
        "perimeter": perimeter,
        "tangent": tangent,
        "normal": normal,
        "curvature": curvature,
    }


def bodyfit(coords: np.ndarray) -> dict[str, np.ndarray]:
    """Body-fitted description of a cell-center point cloud.

    Returns per-point arrays (``eta``, ``s``, ``s_arc``, nearest-surface point, local
    normal, curvature) plus the surface polyline itself.  Every per-point array is a
    function of the point cloud as a *set*, so the result is permutation-equivariant.
    """
    coords = np.ascontiguousarray(coords[:, :2], dtype=np.float64)
    surf, fast = extract_surface(coords)
    geo = surface_geometry(surf)
    n_seg = len(surf)

    dist, tpos = _project_to_polyline(coords, surf)
    d_wall = dist + FIRST_CELL_OFFSET
    eta = (np.log10(d_wall) - LOG_D_LO) / (LOG_D_HI - LOG_D_LO)

    # interpolate surface quantities at the fractional segment position
    j = np.floor(tpos).astype(np.int64) % n_seg
    f = (tpos - np.floor(tpos))[:, None]
    jn = (j + 1) % n_seg
    xs = surf[j] * (1 - f) + surf[jn] * f
    normal = geo["normal"][j] * (1 - f) + geo["normal"][jn] * f
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    g = f[:, 0]  # scalar fields interpolate with the flat weight, not the (n, 1) one
    curvature = geo["curvature"][j] * (1 - g) + geo["curvature"][jn] * g
    arc = geo["arc"][j] + g * np.mod(geo["arc"][jn] - geo["arc"][j], geo["perimeter"])

    return {
        "surface": surf,
        "fast_path": fast,
        "eta": eta,
        "s": tpos / n_seg,  # mesh-following wrap coordinate in [0, 1)
        "s_arc": arc / geo["perimeter"],  # true arc-length fraction in [0, 1)
        "d_wall": d_wall,
        "xs": xs,
        "normal": normal,
        "curvature": curvature,
    }


def surface_descriptor(surf: np.ndarray, n: int = 256) -> np.ndarray:
    """Resample the surface to ``n`` arc-length-uniform points, (n, 2).

    A fixed-length canonical shape code for the geometry-conditioning encoder - unlike
    the 30-d modal vector it means the same thing for FT and NLF.
    """
    closed = np.concatenate([surf, surf[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.linspace(0.0, arc[-1], n, endpoint=False)
    return np.stack(
        [np.interp(target, arc, closed[:, 0]), np.interp(target, arc, closed[:, 1])],
        axis=1,
    )
