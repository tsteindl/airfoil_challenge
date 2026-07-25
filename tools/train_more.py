"""Train two more ensemble members, chosen for diversity rather than more of the same.

The subset analysis said what to add: the ensemble gain comes from *architectural*
diversity (cross-architecture members disagree by ~0.077 rel L2 on Cp against ~0.046 for
same-architecture ones), and a weak member actively hurts a uniform average.  So a third
GAOT seed would be the least useful thing to train.

Instead:

* ``upt_long_s2`` - another UPT, the stronger architecture on this task, at a new seed.
  Gives a second strong cross-architecture partner.
* ``gaot_wide_s3`` - GAOT with a 40x160 latent grid instead of 32x128.  More resolution
  where the shock lives, and structurally further from ``gaot_long_s0`` than a reseed
  would be, so it should also decorrelate more.

Runs sequentially, then hands over to ``tools/select_ensemble.py``.
"""

from __future__ import annotations

import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaot.data import AirfoilData  # noqa: E402
from gaot.train import Config, append_results, train  # noqa: E402

STEPS = 200_000

RUNS = [
    dict(tag="upt_long_s2", arch="upt", seed=2, dim=256, n_blocks=10, n_latent=256,
         note="UPT seed 2 - second strong cross-arch member"),
    dict(tag="gaot_wide_s3", arch="gaot", seed=3, dim=256, n_blocks=8, n_eta=40, n_s=160,
         note="GAOT 40x160 latent grid - more shock resolution, decorrelated from gaot_s0"),
]


def main() -> None:
    data = AirfoilData("cache", device="cuda", seed=0)  # identical split to every other run
    print(data.summary(), flush=True)

    for spec in RUNS:
        note = spec.pop("note")
        tag = spec["tag"]
        print(f"\n{'=' * 70}\n{tag}  ({spec['arch']}, {STEPS} steps)\n{'=' * 70}", flush=True)
        cfg = Config(steps=STEPS, batch_size=8, n_points=12288, lr=3e-4,
                     eval_every=2500, eval_max_cases=150, **spec)
        try:
            out = train(cfg, data=data, ckpt_dir="checkpoints")
        except Exception:
            traceback.print_exc()
            print(f"{tag} FAILED - continuing", flush=True)
            continue
        r = out["best"]["eval"]["per_field"]
        append_results({
            "tag": tag, "steps": STEPS,
            "params_M": round(sum(p.numel() for p in out["model"].parameters()) / 1e6, 2),
            "val_score": round(out["best"]["score"], 4),
            **{k: round(v, 4) for k, v in r.items()},
            "notes": note,
        })
        print(f"{tag}: best val score {out['best']['score']:.4f}", flush=True)

    print(f"\n{'=' * 70}\nre-selecting the ensemble over all checkpoints\n{'=' * 70}", flush=True)
    subprocess.run(
        [sys.executable, "tools/select_ensemble.py", "--out-dir", "submission_build_next"],
        check=False,
    )


if __name__ == "__main__":
    main()
