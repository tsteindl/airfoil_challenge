"""Train the UPT variant, then export whichever architecture scored best overall.

Deliberately a **controlled comparison**: identical step count, batch size, point count,
learning rate, schedule, augmentation, loss and seed to the GAOT runs.  The only thing
that differs is what the latent representation is - a spatially anchored grid read locally
(GAOT) against an unordered token set read globally (UPT).  Parameter counts are matched
to within ~15% (12.5 M vs 14.3 M) by giving UPT ten blocks to GAOT's eight.

Run after the GAOT runs so the two never contend for the GPU.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaot.data import AirfoilData  # noqa: E402
from gaot.export import build_submission  # noqa: E402
from gaot.train import Config, append_results, train  # noqa: E402

STEPS = 200_000
TAG = "upt_long_s0"


def best_checkpoint(ckpt_dir: Path = Path("checkpoints")):
    """Highest held-out score across every checkpoint on disk, whatever its architecture."""
    best = None
    for p in sorted(ckpt_dir.glob("*_best.pt")):
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            score = float(ck["best"]["score"])
        except Exception:
            continue
        arch = ck.get("config", {}).get("arch", "gaot")
        print(f"   {p.name:<28} {arch:<5} {score:.4f}")
        if best is None or score > best[0]:
            best = (score, p, arch)
    return best


def main() -> None:
    data = AirfoilData("cache", device="cuda", seed=0)  # identical split to the GAOT runs
    print(data.summary(), flush=True)

    cfg = Config(
        arch="upt", steps=STEPS, dim=256, n_blocks=10, n_heads=8, n_latent=256,
        batch_size=8, n_points=12288, lr=3e-4,
        eval_every=2500, eval_max_cases=150, seed=0, tag=TAG,
    )
    print(f"\n{'=' * 70}\n{TAG}  (UPT, {STEPS} steps)\n{'=' * 70}", flush=True)
    try:
        out = train(cfg, data=data, ckpt_dir="checkpoints")
        r = out["best"]["eval"]["per_field"]
        append_results({
            "tag": TAG, "steps": STEPS,
            "params_M": round(sum(p.numel() for p in out["model"].parameters()) / 1e6, 2),
            "val_score": round(out["best"]["score"], 4),
            **{k: round(v, 4) for k, v in r.items()},
            "notes": "UPT: perceiver latent set + global cross-attn decode; matched to GAOT runs",
        })
        print(f"{TAG}: best val score {out['best']['score']:.4f}", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"{TAG} FAILED", flush=True)

    print(f"\n{'=' * 70}\nall checkpoints:", flush=True)
    best = best_checkpoint()
    if best is None:
        print("no checkpoints found", flush=True)
        return
    score, path, arch = best
    print(f"\nbest overall: {path.name} ({arch}) @ {score:.4f}", flush=True)
    build_submission(path, out_dir="submission_build")
    print(f"exported submission_build/submission.zip from {path}", flush=True)


if __name__ == "__main__":
    main()
