"""Architecture registry.

Keeps the trainer, the exporter and the submission generator agnostic about which model
they are handling, so a new architecture is a new file plus one entry here rather than
edits scattered across the pipeline.

``SOURCES`` lists the modules :mod:`gaot.export` must embed into ``submission.py`` for a
given architecture, and ``NUMPY_SOURCES`` the torch-free forward pass that backs it.
"""

from __future__ import annotations

from gaot.model import GAOT
from gaot.upt import UPT

MODELS = {"gaot": GAOT, "upt": UPT}

#: torch modules to embed in submission.py, in dependency order
SOURCES = {
    "gaot": ("gaot/model.py",),
    "upt": ("gaot/model.py", "gaot/upt.py"),  # upt reuses GAOT's blocks and heads
}

#: torch-free forward pass embedded alongside, so a sandbox without torch still runs
NUMPY_SOURCES = {
    "gaot": ("gaot/numpy_forward.py",),
    "upt": ("gaot/numpy_forward.py", "gaot/numpy_upt.py"),
}

#: constructor arguments each architecture accepts, filtered out of the flat Config
ARGS = {
    "gaot": ("dim", "n_blocks", "n_heads", "n_eta", "n_s", "patch", "code_dropout"),
    "upt": ("dim", "n_blocks", "n_heads", "n_latent", "code_dropout"),
}


def forward_batch(model, batch):
    """Run a model on a batch dict from :meth:`gaot.data.AirfoilData.batch`.

    One place that knows the argument order, so adding an input (``code_mask``) cannot
    silently leave a call site behind passing the old signature.
    """
    return model(
        batch["coords"], batch["bf"], batch["case"], batch["code"], batch["surf"],
        batch.get("code_mask"),
    )


def build_model(cfg, **overrides):
    """Instantiate the model named by ``cfg.arch`` (or ``cfg['arch']``)."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    arch = get("arch", "gaot")
    if arch not in MODELS:
        raise ValueError(f"unknown arch {arch!r}; known: {sorted(MODELS)}")
    kwargs = {k: get(k) for k in ARGS[arch] if get(k) is not None}
    kwargs.update(overrides)
    return MODELS[arch](**kwargs)
