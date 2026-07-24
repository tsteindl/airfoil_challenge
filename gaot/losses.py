"""Losses and the evaluation metric.

The competition scores ``-log10(mean over fields of ||pred - true|| / ||true||)``, so we
train that quantity directly instead of a proxy.  Relative L2 is scale-free, which is
exactly what this task needs: Pressure and Temperature sit near their freestream values
and have huge denominators, while Cp is centred near zero and has a small one.  An MSE
would let the easy fields dominate the gradient; the relative form reproduces the
scoring weights automatically.

Estimating the ratio on a uniform random subsample of points is consistent - numerator
and denominator are scaled by the same sampling factor - so subsampled training steps
optimise the same objective the full-field evaluation reports.
"""

from __future__ import annotations

import torch

FIELD_NAMES = ("Mach", "CoefPressure", "Pressure", "Temperature")


def relative_l2(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Per-case, per-field relative L2.  ``(B, N, 4) -> (B, 4)``."""
    num = (pred - true).pow(2).sum(1).sqrt()
    den = true.pow(2).sum(1).clamp_min(1e-12).sqrt()
    return num / den


def metric_loss(
    pred: torch.Tensor, true: torch.Tensor, weights: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(loss, per_field_rel_l2)``.

    With uniform weights the loss *is* the score's argument, so lowering it lowers the
    reported error one-for-one.  ``weights`` exists to let a run lean further into Mach
    and Cp, which is where essentially all of the score sits.
    """
    rel = relative_l2(pred, true)
    w = torch.ones(4, device=pred.device) if weights is None else weights
    return (rel * w).sum(-1).mean() / w.sum(), rel.mean(0)


def warmup_mse(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Per-field variance-normalised MSE, used for the first few hundred steps.

    Relative L2 has an unbounded gradient as the numerator approaches zero and is noisy
    while the heads are still near their zero init; this settles them first.
    """
    scale = true.std(dim=(0, 1)).clamp_min(1e-6)
    return ((pred - true) / scale).pow(2).mean()


def score_from_rel(rel_per_field: torch.Tensor) -> float:
    """The leaderboard number: ``-log10`` of the mean over the four fields."""
    return float(-torch.log10(rel_per_field.mean()))
