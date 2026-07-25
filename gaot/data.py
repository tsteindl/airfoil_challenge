"""GPU-resident dataset, group split, and augmentation.

The whole cache is ~2 GB, so it is uploaded to the GPU once and indexed there.  No
dataloader, no host-device copies in the training loop.

Two things here matter for the score rather than for convenience:

* **Split by airfoil, not by case.**  Each geometry contributes three operating cases; if
  those land on both sides of the split, validation measures interpolation between known
  shapes while the hidden test set asks for unseen ones.  Splitting by group is the only
  way the local number predicts the leaderboard (handoff 4.5).
* **Mirror augmentation.**  Reflecting ``y -> -y`` and negating AoA is an exact symmetry
  of the governing equations, so it manufactures genuinely new (geometry, condition)
  samples rather than perturbed ones.  The mirrored airfoil has no computable modal code,
  which is why :class:`~gaot.model.ConditionEncoder` drops the code at random - the
  mirrored sample simply arrives with the code masked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gaot.features import case_features

REGIMES = ("FT", "NLF")


class AirfoilData:
    """Everything the trainer needs, resident on ``device``."""

    def __init__(self, cache_dir: str | Path = "cache", device="cuda", val_frac=0.2, seed=0,
                 extra_dirs=()):
        """``extra_dirs`` appends geometries fetched from the wider UniFoil release.

        Extra geometries always land in **train**, and the held-out split over the original
        cache is computed from the original geometry count alone, so it comes out
        byte-identical to every run made before this option existed.  Without that, a score
        measured with extra data would not be comparable to one measured without it.
        """
        cache_dir = Path(cache_dir)
        self.device = device
        with np.load(cache_dir / "index.npz") as z:
            idx = {k: z[k] for k in z.files}
        self.extra_dirs = [Path(p) for p in extra_dirs]

        self.regimes: dict[str, dict] = {}
        conds = np.concatenate([idx[f"case_cond_{r}"] for r in REGIMES])
        self.stats = {
            "mach_mean": float(conds[:, 0].mean()),
            "mach_std": float(conds[:, 0].std()),
            "aoa_mean": float(conds[:, 1].mean()),
            "aoa_std": float(conds[:, 1].std()),
            "logre_mean": float(np.log10(conds[:, 2]).mean()),
            "logre_std": float(np.log10(conds[:, 2]).std()),
        }

        for ri, r in enumerate(REGIMES):
            cond = idx[f"case_cond_{r}"]
            code = idx[f"geom_code_{r}"]
            # standardise the modal code per regime: FT (14 coeffs, |c| ~ 0.097) and NLF
            # (30 coeffs, ~0.032) are different bases on different scales
            n_coef = 14 if r == "FT" else 30
            mu, sd = code[:, :n_coef].mean(0), code[:, :n_coef].std(0) + 1e-8
            code_std = np.zeros_like(code)
            code_std[:, :n_coef] = (code[:, :n_coef] - mu) / sd
            self.stats[f"code_mean_{r}"], self.stats[f"code_std_{r}"] = mu, sd

            def t(name, dtype=torch.float32):
                a = np.load(cache_dir / f"{name}_{r}.npy", mmap_mode="r")
                return torch.from_numpy(np.ascontiguousarray(a)).to(device, dtype)

            self.regimes[r] = {
                # fields stay fp16 on device (halves 2.4 GB) and are cast per batch
                "fields": t("fields", torch.float16),
                "coords": t("coords"),
                "bodyfit": t("bodyfit"),
                "surfdesc": t("surfdesc"),
                "code": torch.from_numpy(code_std).to(device),
                "code_mask": torch.ones(len(code), 1, device=device),
                "case_geom": torch.from_numpy(idx[f"case_geom_{r}"]).long().to(device),
                "case": torch.from_numpy(
                    case_features(cond[:, 0], cond[:, 1], cond[:, 2], float(r == "FT"), self.stats)
                ).to(device),
                "geom_aid": idx[f"geom_aid_{r}"],
                "regime_idx": ri,
                "n_geom_original": len(code),
            }

        self._split(val_frac, seed)
        for extra in self.extra_dirs:
            self._append(extra)

    def _split(self, val_frac: float, seed: int) -> None:
        """Hold out whole geometries, so all three of a shape's cases stay together."""
        rng = np.random.default_rng(seed)
        self.train_cases, self.val_cases = {}, {}
        for r in REGIMES:
            d = self.regimes[r]
            n_geom = d["coords"].shape[0]
            perm = rng.permutation(n_geom)
            n_val = int(round(n_geom * val_frac))
            val_geom = torch.zeros(n_geom, dtype=torch.bool, device=self.device)
            val_geom[torch.from_numpy(perm[:n_val]).to(self.device)] = True
            is_val = val_geom[d["case_geom"]]
            self.train_cases[r] = torch.nonzero(~is_val).squeeze(1)
            self.val_cases[r] = torch.nonzero(is_val).squeeze(1)
            d["val_geom"] = val_geom

    def _append(self, extra: Path) -> None:
        """Concatenate a fetched cache, all of it into train.

        Conditions are standardised with the *original* statistics rather than recomputed,
        so the input distribution the trained models expect does not shift under them.
        """
        with np.load(extra / "index.npz") as z:
            idx = {k: z[k] for k in z.files}
        for r in REGIMES:
            if f"geom_aid_{r}" not in idx or not len(idx[f"geom_aid_{r}"]):
                continue
            d = self.regimes[r]
            load = lambda name, dt=torch.float32: torch.from_numpy(
                np.ascontiguousarray(np.load(extra / f"{name}_{r}.npy", mmap_mode="r"))
            ).to(self.device, dt)

            new_fields = load("fields", torch.float16)
            if new_fields.shape[1] != d["fields"].shape[1]:
                print(f"[{r}] skipping {extra}: {new_fields.shape[1]} cells "
                      f"!= {d['fields'].shape[1]} in the base cache")
                continue

            n_geom0, n_case0 = d["coords"].shape[0], d["fields"].shape[0]
            cond = idx[f"case_cond_{r}"]
            has_code = idx.get(f"geom_has_code_{r}", np.zeros(len(idx[f"geom_aid_{r}"]), bool))

            d["fields"] = torch.cat([d["fields"], new_fields])
            d["coords"] = torch.cat([d["coords"], load("coords")])
            d["bodyfit"] = torch.cat([d["bodyfit"], load("bodyfit")])
            d["surfdesc"] = torch.cat([d["surfdesc"], load("surfdesc")])
            d["code"] = torch.cat([
                d["code"],
                torch.from_numpy(idx[f"geom_code_{r}"]).to(self.device, torch.float32),
            ])
            d["code_mask"] = torch.cat([
                d["code_mask"],
                torch.from_numpy(has_code.astype(np.float32)).to(self.device)[:, None],
            ])
            d["case_geom"] = torch.cat([
                d["case_geom"],
                torch.from_numpy(idx[f"case_geom_{r}"]).long().to(self.device) + n_geom0,
            ])
            d["case"] = torch.cat([
                d["case"],
                torch.from_numpy(
                    case_features(cond[:, 0], cond[:, 1], cond[:, 2], float(r == "FT"), self.stats)
                ).to(self.device),
            ])
            d["geom_aid"] = np.concatenate([d["geom_aid"], idx[f"geom_aid_{r}"]])
            d["val_geom"] = torch.cat([
                d["val_geom"],
                torch.zeros(len(idx[f"geom_aid_{r}"]), dtype=torch.bool, device=self.device),
            ])
            added = torch.arange(n_case0, d["fields"].shape[0], device=self.device)
            self.train_cases[r] = torch.cat([self.train_cases[r], added])

    # -- batching ------------------------------------------------------------------
    def batch(self, regime: str, case_idx: torch.Tensor, n_points: int | None = None, mirror=False):
        """Assemble one batch.  All cases in a batch share a regime, hence a cell count."""
        d = self.regimes[regime]
        g = d["case_geom"][case_idx]
        coords, bf = d["coords"][g], d["bodyfit"][g]
        fields, surf = d["fields"][case_idx].float(), d["surfdesc"][g]
        case, code = d["case"][case_idx].clone(), d["code"][g]
        code_mask = d["code_mask"][g]

        if mirror:
            # exact symmetry: reflect the geometry, negate AoA, fields are unchanged.
            # s runs counter-clockwise, so reflection reverses it.
            coords = torch.stack([coords[..., 0], -coords[..., 1]], dim=-1)
            surf = torch.roll(torch.stack([surf[..., 0], -surf[..., 1]], -1).flip(1), 1, dims=1)
            bf = bf.clone()
            bf[..., 1] = (1.0 - bf[..., 1]) % 1.0
            bf[..., 2] = (1.0 - bf[..., 2]) % 1.0
            # AoA is standardised, so negating it is not a sign flip on the stored value
            aoa = case[:, 4] * self.stats["aoa_std"] + self.stats["aoa_mean"]
            case[:, 4] = (-aoa - self.stats["aoa_mean"]) / self.stats["aoa_std"]
            case[:, 5] = -case[:, 5]  # sin(aoa); cos is even and stays put
            # a mirrored shape has no modal code, so mask it rather than feed a zero vector
            code = torch.zeros_like(code)
            code_mask = torch.zeros_like(code_mask)

        if n_points is not None and n_points < coords.shape[1]:
            sel = torch.randint(0, coords.shape[1], (coords.shape[0], n_points), device=self.device)
            gather = lambda x: torch.gather(x, 1, sel[..., None].expand(-1, -1, x.shape[-1]))
            coords, bf, fields = gather(coords), gather(bf), gather(fields)

        return dict(coords=coords, bf=bf, fields=fields, case=case, code=code, surf=surf,
                    code_mask=code_mask)

    def sample_train(self, batch_size: int, n_points: int, rng: np.random.Generator, mirror_p=0.5):
        r = REGIMES[int(rng.integers(2))]
        pool = self.train_cases[r]
        pick = pool[torch.randint(0, len(pool), (batch_size,), device=self.device)]
        return self.batch(r, pick, n_points, mirror=bool(rng.random() < mirror_p))

    def summary(self) -> str:
        parts = [
            f"{r}: {len(self.train_cases[r])} train / {len(self.val_cases[r])} val cases, "
            f"{self.regimes[r]['coords'].shape[1]} cells"
            for r in REGIMES
        ]
        mem = sum(
            v.element_size() * v.nelement()
            for d in self.regimes.values()
            for v in d.values()
            if torch.is_tensor(v)
        )
        return " | ".join(parts) + f" | {mem / 1e9:.2f} GB on {self.device}"
