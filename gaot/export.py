"""Build the graded artefact: ``submission.zip`` = ``submission.py`` + ``checkpoints.npz``.

``submission.py`` has to be self-contained - the zip may hold nothing else - so it is
*generated* by concatenating the real module sources (:mod:`gaot.bodyfit`,
:mod:`gaot.features`, :mod:`gaot.model`) with a runtime section.  Embedding the sources
rather than re-typing them means the shipped featuriser is provably the one the weights
were trained against; a change to ``bodyfit.py`` cannot silently desynchronise the two.

Weights go into the npz as fp16, which is lossless enough for inference and keeps a
12 M-parameter model near 24 MB - two orders of magnitude under the 512 MiB cap.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import torch

BASE_NUMPY_MODULES = ("gaot/bodyfit.py", "gaot/features.py")

TORCH_GUARD = '''

# =================================================================================
# torch is optional: the model definition below is only bound if the import succeeds,
# otherwise predict() falls through to the NumPy implementation above
# =================================================================================
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover - exercised by tools/check_submission.py
    _HAS_TORCH = False

if _HAS_TORCH:
'''

HEADER = '''"""Airfoil challenge submission - GAOT body-fitted operator surrogate.

GENERATED FILE - do not edit.  Rebuild with ``python -m gaot.export``.

Interface (called by the evaluator):
    state = load_checkpoint("/submission/checkpoints.npz")
    prediction = predict(state, coords, case_features, geometry_features)  # (n_cells, 4)

Runs on the GPU through torch when torch is importable, and falls back to a pure-NumPy
forward pass otherwise - the sandbox promises GPU access but never promises torch, and
``checkpoints.npz`` implies only NumPy.
"""

from __future__ import annotations

import json
import math

import numpy as np
'''

RUNTIME = '''

# =================================================================================
# submission interface
# =================================================================================
_GAMMA = 1.4
_ARCHS = __ARCHS__  # one entry per ensemble member, in weight order
_MODEL_ARGS = {
    "gaot": ("dim", "n_blocks", "n_heads", "n_eta", "n_s", "patch"),
    "upt": ("dim", "n_blocks", "n_heads", "n_latent"),
}


def _build_torch_model(arch, cfg):
    """Only the embedded architectures' classes exist, so resolve by name at call time."""
    cls = globals()["UPT" if arch == "upt" else "GAOT"]
    return cls(code_dropout=0.0, **{k: cfg[k] for k in _MODEL_ARGS[arch] if k in cfg})


def _run_numpy(arch, weights, cfg, *args):
    fn = globals()["numpy_forward_upt" if arch == "upt" else "numpy_forward"]
    return fn(weights, cfg, *args)


def load_checkpoint(path):
    """Build every ensemble member once.  Called a single time by the evaluator.

    Weights are stored flat as ``m<i>.<param>``; the members share one set of
    normalisation statistics because they were trained on the same split.
    """
    z = np.load(path, allow_pickle=False)
    cfgs = json.loads(bytes(z["config_json"]).decode("utf-8"))
    stats = json.loads(bytes(z["stats_json"]).decode("utf-8"))

    members = []
    for i, cfg in enumerate(cfgs):
        prefix = f"m{i}."
        weights = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
        members.append({"arch": _ARCHS[i], "cfg": cfg, "weights": weights})

    state = {"members": members, "stats": stats, "backend": "numpy", "device": "cpu"}
    if _HAS_TORCH:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            for m in members:
                model = _build_torch_model(m["arch"], m["cfg"])
                model.load_state_dict(
                    {k: torch.from_numpy(v.astype(np.float32)) for k, v in m["weights"].items()}
                )
                m["model"] = model.eval().to(device)
            state["device"] = device
            state["backend"] = "torch-" + device
        except Exception:  # CUDA unavailable or a load mismatch -> NumPy path
            for m in members:
                m.pop("model", None)
    state["backend"] += f" x{len(members)}" if len(members) > 1 else ""
    return state


def _prepare(state, coords, case_features_in, geometry_features):
    """Featurisation, shared by every member and both backends - computed once per case."""
    coords = np.ascontiguousarray(np.asarray(coords, dtype=np.float64)[:, :2])
    bf = bodyfit(coords)
    is_ft = bool(float(case_features_in[0]) >= 0.5)
    stats = state["stats"]
    case = case_features(
        float(case_features_in[2]), float(case_features_in[3]),
        float(case_features_in[4]), float(is_ft), stats,
    ).reshape(1, 8)
    code = standardise_code(geometry_features, is_ft, stats).reshape(1, 30)
    surf = surface_descriptor(bf["surface"], 256).reshape(1, 256, 2).astype(np.float32)
    # the trainer read these back from an fp16 cache, so round identically here
    point = np.stack(
        [bf["eta"], bf["s"], bf["s_arc"], np.log1p(bf["curvature"])], axis=1
    ).astype(np.float16).astype(np.float32)[None]
    return coords.astype(np.float32)[None], point, case, code, surf


def predict(state, coords, case_features, geometry_features):
    """Predict [Mach, CoefPressure, Pressure, Temperature] at every cell centre.

    Members are averaged on the four output fields.  Pressure is affine in Cp, so the
    average stays exactly consistent between those two; Temperature is evaluated per
    member from its own Mach before averaging, which is what the held-out ensemble score
    was measured with.
    """
    xy, point, case, code, surf = _prepare(state, coords, case_features, geometry_features)
    total = None
    for m in state["members"]:
        if "model" in m:
            dev = state["device"]
            t = lambda a: torch.from_numpy(a).to(dev)
            with torch.no_grad():
                out = m["model"](t(xy), t(point), t(case), t(code), t(surf))
            out = out[0].float().cpu().numpy()
        else:
            out = _run_numpy(m["arch"], m["weights"], m["cfg"], xy, point, case, code, surf)[0]
        total = out.astype(np.float64) if total is None else total + out
    return np.ascontiguousarray(total / len(state["members"]))
'''


def _strip_imports(src: str) -> str:
    """Drop imports the generated header already provides (``__future__`` must be first).

    Everything ends up in one module namespace, so cross-module ``from gaot...`` imports
    have to go - including the parenthesised multi-line form, which would otherwise leave
    its dangling name list behind as a syntax error.
    """
    src = re.sub(r"^from gaot[\w.]* import \([^)]*\)\n", "", src, flags=re.M)
    drop = (
        r"^(from __future__ import annotations|import math|import numpy as np"
        r"|import torch(\.\w+)?( as \w+)?|from gaot[\w.]* import .*)\n"
    )
    return re.sub(drop, "", src, flags=re.M)


def _indent(src: str) -> str:
    return "".join(("    " + ln if ln.strip() else ln) for ln in src.splitlines(keepends=True))


def export_npz(ckpts: list[dict], out_path: str | Path) -> Path:
    """Write every member's weights + configs + shared statistics to ``checkpoints.npz``.

    fp16 is lossless enough for inference and keeps a three-model ensemble near 70 MB
    against the 512 MiB cap.  Members are namespaced ``m<i>.<param>``.
    """
    out_path = Path(out_path)
    arrays: dict[str, np.ndarray] = {}
    for i, ck in enumerate(ckpts):
        for k, v in ck["state_dict"].items():
            arrays[f"m{i}.{k}"] = v.detach().cpu().numpy().astype(np.float16)

    # members must agree on normalisation, or their inputs mean different things
    stats = ckpts[0]["stats"]
    for ck in ckpts[1:]:
        if json.dumps(ck["stats"], sort_keys=True) != json.dumps(stats, sort_keys=True):
            raise ValueError("ensemble members were trained with different normalisation stats")

    to_json = lambda o: np.frombuffer(json.dumps(o).encode("utf-8"), dtype=np.uint8)
    arrays["config_json"] = to_json([ck["config"] for ck in ckpts])
    arrays["stats_json"] = to_json(stats)
    np.savez_compressed(out_path, **arrays)
    return out_path


def _dedup(*groups) -> list[str]:
    """Union of module lists, order preserved (dependencies must stay ahead of users)."""
    out: list[str] = []
    for group in groups:
        for mod in group:
            if mod not in out:
                out.append(mod)
    return out


def render_submission_py(repo_root: str | Path = ".", archs=("gaot",)) -> str:
    """Concatenate the live module sources needed by ``archs`` with the runtime section.

    An ensemble may mix architectures, so the sources embedded are the union over its
    members - each appearing once, in dependency order.
    """
    from gaot.arch import NUMPY_SOURCES, SOURCES

    repo_root = Path(repo_root)
    banner = lambda m: f"\n\n# {'=' * 79}\n# embedded verbatim from {m}\n# {'=' * 79}\n"
    read = lambda m: _strip_imports((repo_root / m).read_text())

    parts = [HEADER]
    for mod in _dedup(BASE_NUMPY_MODULES, *(NUMPY_SOURCES[a] for a in archs)):
        parts += [banner(mod), read(mod)]
    parts.append(TORCH_GUARD)
    for mod in _dedup(*(SOURCES[a] for a in archs)):
        parts += [_indent(banner(mod)), _indent(read(mod))]
    parts.append(RUNTIME.replace("__ARCHS__", repr(list(archs))))
    return "".join(parts)


def build_submission(
    checkpoint_paths,
    out_dir: str | Path = "submission_build",
    repo_root: str | Path = ".",
    zip_name: str = "submission.zip",
) -> Path:
    """Package one checkpoint, or several as an averaged ensemble."""
    if isinstance(checkpoint_paths, (str, Path)):
        checkpoint_paths = [checkpoint_paths]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in checkpoint_paths]
    archs = [ck["config"].get("arch", "gaot") for ck in ckpts]

    npz = export_npz(ckpts, out_dir / "checkpoints.npz")
    py = out_dir / "submission.py"
    py.write_text(render_submission_py(repo_root, archs))
    members = ", ".join(
        f"{Path(p).stem}({a})" for p, a in zip(checkpoint_paths, archs)
    )
    print(f"members ({len(ckpts)}): {members}")

    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(py, "submission.py")  # zip root only - no folders
        z.write(npz, "checkpoints.npz")
    size = zip_path.stat().st_size
    print(
        f"{zip_path}  {size / 1e6:.1f} MB "
        f"({size / (512 * 1024 * 1024) * 100:.1f}% of the 512 MiB cap)"
    )
    return zip_path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", nargs="+", help="one checkpoint, or several to ensemble")
    ap.add_argument("--out-dir", default="submission_build")
    args = ap.parse_args()
    build_submission(args.checkpoint, args.out_dir)
