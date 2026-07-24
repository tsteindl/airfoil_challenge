"""Overnight training driver: two long runs, then export whichever scored best.

Rationale for the shape of this: the measured generalisation gap is 38% (mean rel L2
0.0201 on seen geometries vs 0.0277 on unseen), so the model is limited by how many
*shapes* it has seen, not by how well it fits the ones it has.  Simply running more steps
on the same 1600 training geometries therefore has bounded headroom, and past some point
only overfits.

That is safe here because :func:`gaot.train.train` checkpoints on **best held-out score**,
not last step - an overfitting tail cannot make the result worse than its own best point.
Two independent seeds are used rather than one longer run, so a bad run cannot cost the
whole night, and the two remain available to ensemble later.

Everything else is identical to the run that scored 1.5568.  No architecture or loss
changes.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaot.data import AirfoilData  # noqa: E402
from gaot.evaluate import evaluate, format_eval  # noqa: E402
from gaot.export import build_submission  # noqa: E402
from gaot.train import Config, append_results, train  # noqa: E402

STEPS = 200_000
RUNS = [("gaot_long_s0", 0), ("gaot_long_s1", 1)]


def main() -> None:
    data = AirfoilData("cache", device="cuda", seed=0)  # split is fixed by seed=0
    print(data.summary(), flush=True)

    results = []
    for tag, seed in RUNS:
        print(f"\n{'=' * 70}\n{tag}  (seed {seed}, {STEPS} steps)\n{'=' * 70}", flush=True)
        cfg = Config(
            steps=STEPS, dim=256, n_blocks=8, n_eta=32, n_s=128, patch=2,
            batch_size=8, n_points=12288, lr=3e-4,
            eval_every=2500, eval_max_cases=150, seed=seed, tag=tag,
        )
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
            "notes": f"overnight long run, seed {seed}, same arch as gaot_v1",
        })
        results.append((out["best"]["score"], tag))
        print(f"{tag}: best val score {out['best']['score']:.4f}", flush=True)

    if not results:
        print("\nno run completed; keeping the existing gaot_v1 submission", flush=True)
        return

    results.sort(reverse=True)
    best_score, best_tag = results[0]
    print(f"\n{'=' * 70}\nbest: {best_tag} @ {best_score:.4f}", flush=True)
    for s, t in results:
        print(f"   {t:<16} {s:.4f}", flush=True)
    print(f"   {'gaot_v1':<16} 1.5568   (previous)", flush=True)

    if best_score > 1.5568:
        ckpt = f"checkpoints/{best_tag}_best.pt"
        build_submission(ckpt, out_dir="submission_build")
        print(f"exported submission_build/submission.zip from {ckpt}", flush=True)
    else:
        print("no improvement on gaot_v1; leaving the existing submission in place", flush=True)


if __name__ == "__main__":
    main()
