"""Input featurisation shared by training and the shipped submission.

Kept free of torch so ``export.py`` can embed it verbatim into ``submission.py``; any
change here therefore reaches both sides at once and the two can never drift.
"""

from __future__ import annotations

import numpy as np


def case_features(mach, aoa, reynolds, is_ft, stats) -> np.ndarray:
    """Raw manifest / evaluator values -> the 8-vector the model consumes.

    Slot 2 stays the **raw** freestream Mach because the physics-tied heads need it
    unnormalised to rebuild Pressure and Temperature from Cp; slot 3 is its standardised
    copy.  The evaluator applies no normalisation of its own, so everything is done here.
    """
    mach, aoa, reynolds = np.atleast_1d(mach), np.atleast_1d(aoa), np.atleast_1d(reynolds)
    aoa_rad = np.deg2rad(aoa)
    is_ft = np.broadcast_to(np.asarray(is_ft, float), mach.shape)
    return np.stack(
        [
            is_ft,
            1.0 - is_ft,
            mach,
            (mach - stats["mach_mean"]) / stats["mach_std"],
            (aoa - stats["aoa_mean"]) / stats["aoa_std"],
            np.sin(aoa_rad),
            np.cos(aoa_rad),
            (np.log10(reynolds) - stats["logre_mean"]) / stats["logre_std"],
        ],
        axis=-1,
    ).astype(np.float32)


def standardise_code(code30, is_ft: bool, stats) -> np.ndarray:
    """Standardise the 30-d modal vector with the statistics of its own regime.

    FT carries 14 real coefficients zero-padded to 30 and NLF carries 30, on different
    scales and in different modal bases, so slot *i* means different things in the two.
    Standardising per regime is what lets the two adapters in the model share an output
    space (handoff 6).
    """
    code30 = np.asarray(code30, dtype=np.float64).reshape(-1)
    n = 14 if is_ft else 30
    key = "FT" if is_ft else "NLF"
    mu = np.asarray(stats[f"code_mean_{key}"], dtype=np.float64)
    sd = np.asarray(stats[f"code_std_{key}"], dtype=np.float64)
    out = np.zeros(30, dtype=np.float32)
    out[:n] = (code30[:n] - mu) / sd
    return out
