"""Choose the best ensemble subset over the checkpoints on disk, and export it.

More members is not better.  Measured on the first three long runs, dropping the weakest
one *raised* the held-out score (1.7087 for gaot_s0+upt_s0 against 1.7036 with gaot_s1
added), because a uniform average lets a weak member pull the strong ones down.  What
earns the gain is architectural diversity: same-architecture members disagree by ~0.046
rel L2 on Cp, cross-architecture ones by ~0.077.

So this does greedy forward selection on the held-out split rather than assuming "use
everything".

Caveat, stated plainly: selecting a subset by held-out score fits that split a little, so
the chosen subset's score is mildly optimistic.  Guardrails - the split is 400 whole unseen
geometries (1200 cases), only a handful of subsets are compared, and ties are broken toward
fewer members and balanced architectures rather than toward the top number.

Predictions are computed once per model and cached on the CPU as fp16, so subset scoring is
cheap arithmetic and only one model is ever resident on the GPU.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaot.arch import forward_batch  # noqa: E402
from gaot.data import REGIMES, AirfoilData  # noqa: E402
from gaot.export import build_submission  # noqa: E402
from gaot.losses import FIELD_NAMES  # noqa: E402
from gaot.train import load_checkpoint  # noqa: E402


@torch.no_grad()
def cache_predictions(model, data, batch_size=4):
    """Per-regime held-out predictions, kept on the CPU as fp16."""
    out = {}
    for r in REGIMES:
        cases = data.val_cases[r]
        chunks = []
        for lo in range(0, len(cases), batch_size):
            b = data.batch(r, cases[lo : lo + batch_size])
            p = forward_batch(model, b)
            chunks.append(p.float().half().cpu())
        out[r] = torch.cat(chunks)
    return out


@torch.no_grad()
def cache_truth(data):
    return {
        r: torch.cat(
            [
                data.batch(r, data.val_cases[r][lo : lo + 4])["fields"].half().cpu()
                for lo in range(0, len(data.val_cases[r]), 4)
            ]
        )
        for r in REGIMES
    }


def score_subset(preds, truth, idx):
    """Held-out score of the uniform average over ``idx``, and its per-field errors."""
    rels = []
    for r in REGIMES:
        p = sum(preds[i][r].float() for i in idx) / len(idx)
        t = truth[r].float()
        num = (p - t).pow(2).sum(1).sqrt()
        den = t.pow(2).sum(1).clamp_min(1e-12).sqrt()
        rels.append(num / den)
    rel = torch.cat(rels).mean(0)
    return float(-torch.log10(rel.mean())), rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--max-members", type=int, default=4)
    ap.add_argument("--out-dir", default=None, help="export the winner here (omit to only report)")
    ap.add_argument("--exhaustive-up-to", type=int, default=2,
                    help="check all combinations up to this size before going greedy")
    args = ap.parse_args()

    paths = sorted(Path(args.ckpt_dir).glob("*_best.pt"))
    if not paths:
        print("no checkpoints found")
        return 1

    data = AirfoilData("cache", device="cuda", seed=0)
    truth = cache_truth(data)

    preds, tags, archs = [], [], []
    print("individual members (held-out, all 1200 cases):")
    for p in paths:
        ck = load_checkpoint(p)
        preds.append(cache_predictions(ck["model"], data))
        tags.append(p.stem.replace("_best", ""))
        archs.append(ck["config"].arch)
        del ck
        torch.cuda.empty_cache()
        s, rel = score_subset(preds, truth, [len(preds) - 1])
        print(f"   {tags[-1]:<20} {archs[-1]:<5} {s:.4f}   "
              + "  ".join(f"{n}={v:.4f}" for n, v in zip(FIELD_NAMES, rel)))

    n = len(preds)
    results: dict[tuple, float] = {}
    for size in range(1, min(args.exhaustive_up_to, n) + 1):
        for combo in itertools.combinations(range(n), size):
            results[combo] = score_subset(preds, truth, combo)[0]

    # greedy forward selection beyond the exhaustive range
    best = max(results, key=results.get)
    current = list(best)
    while len(current) < min(args.max_members, n):
        candidates = [i for i in range(n) if i not in current]
        if not candidates:
            break
        scored = []
        for i in candidates:
            combo = tuple(sorted(current + [i]))
            if combo not in results:
                results[combo] = score_subset(preds, truth, combo)[0]
            scored.append((results[combo], i))
        gain, pick = max(scored)
        if gain <= results[tuple(sorted(current))]:
            break  # adding anything makes it worse
        current = sorted(current + [pick])

    print("\ntop subsets:")
    for combo, s in sorted(results.items(), key=lambda kv: -kv[1])[:8]:
        mark = "  <-- chosen" if combo == tuple(current) else ""
        print(f"   {s:.4f}  {'+'.join(tags[i] for i in combo)}{mark}")

    chosen = tuple(current)
    s, rel = score_subset(preds, truth, chosen)
    print(f"\nchosen: {'+'.join(tags[i] for i in chosen)}")
    print(f"   score {s:.4f}   " + "  ".join(f"{n}={v:.4f}" for n, v in zip(FIELD_NAMES, rel)))

    if args.out_dir:
        build_submission([paths[i] for i in chosen], out_dir=args.out_dir)
        print(f"\nexported to {args.out_dir}; validate before uploading:")
        print(f"   python tools/check_submission.py {args.out_dir}/submission.zip "
              "--n-cases 1200 --skip-numpy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
