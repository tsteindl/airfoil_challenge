"""Full-field evaluation with the evaluator's own formula."""

from __future__ import annotations

import torch

from gaot.data import REGIMES
from gaot.losses import FIELD_NAMES, relative_l2


@torch.no_grad()
def evaluate(model, data, split="val", batch_size=4, max_cases=None, device="cuda"):
    """Relative L2 per field over held-out cases, scored on **every** cell.

    Subsampling is fine for training but not for reporting: the metric is a ratio of
    norms over the whole field, and the shock cells that dominate the error are a small
    fraction of the points.
    """
    model.eval()
    pool = data.val_cases if split == "val" else data.train_cases
    totals, n_seen = [], 0
    for r in REGIMES:
        cases = pool[r]
        if max_cases is not None:
            cases = cases[:max_cases]
        for lo in range(0, len(cases), batch_size):
            b = data.batch(r, cases[lo : lo + batch_size])
            with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
                pred = model(b["coords"], b["bf"], b["case"], b["code"], b["surf"])
            totals.append(relative_l2(pred.float(), b["fields"]))
            n_seen += len(b["fields"])
    rel = torch.cat(totals).mean(0)
    model.train()
    return {
        "per_field": {k: float(v) for k, v in zip(FIELD_NAMES, rel)},
        "mean_rel_l2": float(rel.mean()),
        "score": float(-torch.log10(rel.mean())),
        "n_cases": n_seen,
    }


def format_eval(res: dict) -> str:
    fields = "  ".join(f"{k}={v:.4f}" for k, v in res["per_field"].items())
    return f"score={res['score']:.4f}  mean_rel_l2={res['mean_rel_l2']:.4f}  |  {fields}"
