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
_ARCH = "__ARCH__"
_MODEL_ARGS = {
    "gaot": ("dim", "n_blocks", "n_heads", "n_eta", "n_s", "patch"),
    "upt": ("dim", "n_blocks", "n_heads", "n_latent"),
}


def _build_torch_model(cfg):
    """Only the embedded architecture's class exists, so resolve it at call time."""
    cls = globals()["UPT" if _ARCH == "upt" else "GAOT"]
    return cls(code_dropout=0.0, **{k: cfg[k] for k in _MODEL_ARGS[_ARCH] if k in cfg})


def _run_numpy(weights, cfg, *args):
    fn = globals()["numpy_forward_upt" if _ARCH == "upt" else "numpy_forward"]
    return fn(weights, cfg, *args)


def _load_npz(path):
    z = np.load(path, allow_pickle=False)
    cfg = json.loads(bytes(z["config_json"]).decode("utf-8"))
    stats = json.loads(bytes(z["stats_json"]).decode("utf-8"))
    weights = {k: z[k] for k in z.files if not k.endswith("_json")}
    return cfg, stats, weights


def load_checkpoint(path):
    """Build the model once.  Called a single time by the evaluator."""
    cfg, stats, weights = _load_npz(path)
    state = {"cfg": cfg, "stats": stats, "weights": weights, "backend": "numpy"}
    if _HAS_TORCH:
        try:
            model = _build_torch_model(cfg)
            model.load_state_dict(
                {k: torch.from_numpy(v.astype(np.float32)) for k, v in weights.items()}
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            state["model"] = model.eval().to(device)
            state["device"] = device
            state["backend"] = "torch-" + device
        except Exception:  # CUDA unavailable or a load mismatch -> NumPy path
            state.pop("model", None)
    return state


def _prepare(state, coords, case_features_in, geometry_features):
    """Shared featurisation for both backends."""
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
    """Predict [Mach, CoefPressure, Pressure, Temperature] at every cell centre."""
    xy, point, case, code, surf = _prepare(state, coords, case_features, geometry_features)
    if "model" in state:
        dev = state["device"]
        t = lambda a: torch.from_numpy(a).to(dev)
        with torch.no_grad():
            out = state["model"](t(xy), t(point), t(case), t(code), t(surf))
        out = out[0].float().cpu().numpy()
    else:
        out = _run_numpy(state["weights"], state["cfg"], xy, point, case, code, surf)[0]
    return np.ascontiguousarray(out.astype(np.float64))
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


def export_npz(ckpt: dict, out_path: str | Path) -> Path:
    """Write weights + config + normalisation statistics to ``checkpoints.npz``."""
    out_path = Path(out_path)
    arrays = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in ckpt["state_dict"].items()}
    to_json = lambda o: np.frombuffer(json.dumps(o).encode("utf-8"), dtype=np.uint8)
    arrays["config_json"] = to_json(ckpt["config"])
    arrays["stats_json"] = to_json(ckpt["stats"])
    np.savez_compressed(out_path, **arrays)
    return out_path


def render_submission_py(repo_root: str | Path = ".", arch: str = "gaot") -> str:
    """Concatenate the live module sources for ``arch`` with the runtime section."""
    from gaot.arch import NUMPY_SOURCES, SOURCES

    repo_root = Path(repo_root)
    banner = lambda m: f"\n\n# {'=' * 79}\n# embedded verbatim from {m}\n# {'=' * 79}\n"
    read = lambda m: _strip_imports((repo_root / m).read_text())

    parts = [HEADER]
    for mod in BASE_NUMPY_MODULES + tuple(NUMPY_SOURCES[arch]):
        parts += [banner(mod), read(mod)]
    parts.append(TORCH_GUARD)
    for mod in SOURCES[arch]:
        parts += [_indent(banner(mod)), _indent(read(mod))]
    parts.append(RUNTIME.replace("__ARCH__", arch))
    return "".join(parts)


def build_submission(
    checkpoint_path: str | Path,
    out_dir: str | Path = "submission_build",
    repo_root: str | Path = ".",
    zip_name: str = "submission.zip",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    arch = ckpt["config"].get("arch", "gaot")
    npz = export_npz(ckpt, out_dir / "checkpoints.npz")
    py = out_dir / "submission.py"
    py.write_text(render_submission_py(repo_root, arch))
    print(f"architecture: {arch}")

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

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out-dir", default="submission_build")
    args = ap.parse_args()
    build_submission(args.checkpoint, args.out_dir)
