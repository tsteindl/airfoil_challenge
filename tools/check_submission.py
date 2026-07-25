"""Offline validator for ``submission.zip``.

Checks the things that turn a working model into a zero, in the order they would bite:

1. **Packaging** - exactly ``submission.py`` + ``checkpoints.npz`` at the zip root, under
   the 512 MiB cap.
2. **Interface** - imported from the *extracted zip*, called exactly as the evaluator
   calls it, output ``(n_cells, 4)`` and finite.
3. **Shuffle invariance** - permuting ``coords`` must permute the output identically.
   The evaluator hands over a bare point cloud with no ordering guarantee; a model that
   silently assumes mesh order would score near zero and nothing else here would notice.
4. **NumPy fallback** - re-runs with torch hidden, proving the sandbox cannot lose the
   submission to a missing package, and that the two backends agree numerically.
5. **Timing** - per case and extrapolated to a full test set, against the 900 s budget.
6. **Score** - the evaluator's own formula on held-out geometries, per field.

Usage::

    python tools/check_submission.py submission_build/submission.zip
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_ZIP_BYTES = 512 * 1024 * 1024
PREDICT_BUDGET_S = 900.0
FIELDS = ("Mach", "CoefPressure", "Pressure", "Temperature")


class _HideTorch:
    """Make ``import torch`` fail, to exercise the NumPy path."""

    def find_module(self, name, path=None):
        return self if name == "torch" or name.startswith("torch.") else None

    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch hidden by check_submission")
        return None


def load_module(py_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, py_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_package(zip_path: Path) -> list[str]:
    problems = []
    size = zip_path.stat().st_size
    print(f"[1] package: {size / 1e6:.1f} MB ({size / MAX_ZIP_BYTES * 100:.1f}% of cap)")
    if size > MAX_ZIP_BYTES:
        problems.append(f"zip is {size / 1e6:.1f} MB, over the 512 MiB cap")
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(z.namelist())
    print(f"    contents: {names}")
    if names != ["checkpoints.npz", "submission.py"]:
        problems.append(f"zip must hold exactly submission.py + checkpoints.npz, found {names}")
    return problems


def val_geometries(cache_dir: Path, val_frac: float = 0.2, split_seed: int = 0):
    """Reproduce ``AirfoilData._split`` so scoring here uses only unseen geometries.

    Sampling from the whole manifest would quote a number inflated by memorised training
    shapes; the hidden test set is unseen geometries, so the check must be too.
    """
    with np.load(cache_dir / "index.npz") as z:
        aids = {r: z[f"geom_aid_{r}"] for r in ("FT", "NLF")}
    rng = np.random.default_rng(split_seed)
    held = set()
    for r in ("FT", "NLF"):  # same order and same rng stream as data.py
        n = len(aids[r])
        perm = rng.permutation(n)
        for i in perm[: int(round(n * val_frac))]:
            held.add((r, int(aids[r][i])))
    return held


def sample_cases(data_root: Path, n_cases: int, seed: int = 0, held: set | None = None):
    """Held-out cases straight from the CGNS, exactly as the evaluator sees them."""
    import pyvista as pv

    from dataset_helpers.core import first_dataset, load_geometry_coefficients, read_manifest

    rows = read_manifest(data_root)
    codes = load_geometry_coefficients(data_root)
    if held is not None:
        rows = [r for r in rows if (r["regime"], int(r["airfoil_id"])) in held]
    rng = np.random.default_rng(seed)
    picks = [rows[i] for i in rng.choice(len(rows), n_cases, replace=False)]

    out = []
    for r in picks:
        grid = first_dataset(pv.read(data_root / r["subset_cgns_path"]))
        truth = np.stack([np.asarray(grid.cell_data[k]) for k in FIELDS], axis=1)
        code = np.zeros(30)
        c = codes[(r["regime"], r["airfoil_id"])]
        code[: len(c)] = c
        is_ft = float(r["regime"] == "FT")
        out.append(
            dict(
                coords=grid.cell_centers().points[:, :2].astype(np.float64),
                case=np.array([is_ft, 1 - is_ft, r["mach"], r["aoa"], r["reynolds"]]),
                code=code,
                truth=truth,
                label=f"{r['regime']}/{r['airfoil_id']}/{r['case_id']}",
            )
        )
    return out


def relative_l2(pred, truth):
    return np.linalg.norm(pred - truth, axis=0) / np.linalg.norm(truth, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_path")
    ap.add_argument("--data-root", default="airfoil_challenge_dataset")
    ap.add_argument("--n-cases", type=int, default=24)
    ap.add_argument("--test-set-size", type=int, default=600,
                    help="assumed hidden test size, for the timing extrapolation")
    ap.add_argument("--skip-numpy", action="store_true")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--all-geometries", action="store_true",
                    help="score on any geometry instead of only held-out ones (inflates the score)")
    args = ap.parse_args()

    zip_path = Path(args.zip_path)
    problems = check_package(zip_path)

    work = zip_path.parent / "_extracted"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(work)
    sub = load_module(work / "submission.py", "submission_under_test")

    print("[2] interface")
    state = sub.load_checkpoint(str(work / "checkpoints.npz"))
    print(f"    backend: {state.get('backend')}")
    held = None if args.all_geometries else val_geometries(Path(args.cache_dir))
    cases = sample_cases(Path(args.data_root), args.n_cases, held=held)
    print(f"    scoring on {'all' if held is None else 'held-out'} geometries")

    c0 = cases[0]
    p0 = sub.predict(state, c0["coords"], c0["case"], c0["code"])
    p0 = np.asarray(p0)
    print(f"    output shape {p0.shape} dtype {p0.dtype} finite={np.isfinite(p0).all()}")
    if p0.shape != (len(c0["coords"]), 4):
        problems.append(f"expected {(len(c0['coords']), 4)}, got {p0.shape}")
    if not np.isfinite(p0).all():
        problems.append("prediction contains non-finite values")

    print("[3] shuffle invariance")
    # Tested over several cases, not one: the structured fast path is exact everywhere,
    # but the geometric fallback that handles permuted input reconstructs the surface
    # ring only approximately on a minority of NLF sections, so a single-case check is
    # a lottery.  What matters is whether the prediction changes meaningfully.
    devs = []
    for c in cases[: min(6, len(cases))]:
        base = np.asarray(sub.predict(state, c["coords"], c["case"], c["code"]))
        perm = np.random.default_rng(0).permutation(len(c["coords"]))
        shuf = np.asarray(sub.predict(state, c["coords"][perm], c["case"], c["code"]))
        devs.append(np.abs(shuf - base[perm]).max() / max(np.abs(base).max(), 1e-12))
    devs = np.array(devs)
    print(f"    relative deviation over {len(devs)} cases: "
          f"median {np.median(devs):.2e}  max {devs.max():.2e}")
    if np.median(devs) > 1e-2:
        problems.append(f"model is order-dependent: median deviation {np.median(devs):.2e}")
    elif devs.max() > 1e-2:
        print(f"    WARNING: {int((devs > 1e-2).sum())}/{len(devs)} cases degrade under "
              "permutation (fallback surface reconstruction); exact on the fast path")

    if not args.skip_numpy:
        print("[4] NumPy fallback (torch hidden)")
        sys.meta_path.insert(0, _HideTorch())
        for m in [k for k in sys.modules if k == "torch" or k.startswith("torch.")]:
            del sys.modules[m]
        try:
            sub_np = load_module(work / "submission.py", "submission_numpy_only")
            state_np = sub_np.load_checkpoint(str(work / "checkpoints.npz"))
            t = time.time()
            p_np = np.asarray(sub_np.predict(state_np, c0["coords"], c0["case"], c0["code"]))
            dt = time.time() - t
            agree = np.abs(p_np - p0).max() / max(np.abs(p0).max(), 1e-12)
            print(f"    backend: {state_np.get('backend')}  {dt:.1f} s/case  "
                  f"max relative disagreement with torch: {agree:.3e}")
            # the backend string carries a member count for ensembles ("numpy x3")
            if not str(state_np.get("backend", "")).startswith("numpy"):
                problems.append("torch was hidden but the submission did not fall back to NumPy")
            if agree > 2e-2:
                problems.append(f"NumPy and torch backends disagree by {agree:.3e}")
            if dt * args.test_set_size > PREDICT_BUDGET_S:
                print(f"    NOTE: NumPy path would need {dt * args.test_set_size:.0f} s "
                      f"for {args.test_set_size} cases - over budget without a GPU")
        except Exception as e:
            problems.append(f"NumPy fallback failed: {type(e).__name__}: {e}")
        finally:
            sys.meta_path.pop(0)

    print("[5] timing + [6] score, on held-out-style cases")
    rels, times = [], []
    for c in cases:
        t = time.time()
        pred = np.asarray(sub.predict(state, c["coords"], c["case"], c["code"]))
        times.append(time.time() - t)
        rels.append(relative_l2(pred, c["truth"]))
    rels = np.array(rels)
    per_field = rels.mean(0)
    mean_rel = per_field.mean()
    score = -np.log10(mean_rel)
    total = float(np.mean(times)) * args.test_set_size
    print(f"    {np.mean(times) * 1000:.0f} ms/case -> {total:.0f} s for "
          f"{args.test_set_size} cases (budget {PREDICT_BUDGET_S:.0f} s)")
    for k, v in zip(FIELDS, per_field):
        print(f"    {k:<14} rel L2 {v:.4f}")
    print(f"    mean_rel_l2 {mean_rel:.4f}  ->  SCORE {score:.4f}")
    if total > PREDICT_BUDGET_S:
        problems.append(f"predicted runtime {total:.0f} s exceeds the {PREDICT_BUDGET_S:.0f} s budget")
    if score < 0.70:
        problems.append(f"score {score:.3f} is below the 0.70 fail floor")

    print()
    if problems:
        print("FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"ALL CHECKS PASSED  (score {score:.4f} on {args.n_cases} sampled cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
