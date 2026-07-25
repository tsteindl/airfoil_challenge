# Challenge 4 — Airfoil field surrogate (GAOT)

Learn `(airfoil shape, flight condition) → steady RANS field` for 2-D transonic flow and
reproduce it in one forward pass. Scored as `score = -log10(mean_rel_l2)` over
`[Mach, Cp, Pressure, Temperature]`; **0.70 is the fail floor, 1.70 is full marks**.

Start with **`gaot_airfoil.ipynb`** — it runs the whole pipeline and every heavy stage is
cached, so a fresh run reloads rather than recomputes. Design rationale is in
[`CHALLENGE4_HANDOFF.md`](CHALLENGE4_HANDOFF.md).

## Result

**Held-out score 1.7038** — 1200 cases on 400 geometries never seen in training, scored on
every cell with the evaluator's own formula, measured *through the packaged submission*.
That clears the 1.70 full-marks anchor. Per-run numbers and the architecture comparison are
in [`RESULTS.md`](RESULTS.md); banked uploadable zips in [`submissions/`](submissions/MANIFEST.md).

| | Mach | Cp | Pressure | Temperature | mean rel L2 | score |
|---|---|---|---|---|---|---|
| freestream baseline | 0.645 | 1.000 | 0.228 | 0.076 | 0.4864 | 0.313 |
| GAOT, 25 k steps (24.5 min) | 0.0359 | 0.0571 | 0.0128 | 0.0053 | 0.0277 | 1.5568 |
| GAOT, 200 k steps | 0.0273 | 0.0482 | 0.0108 | 0.0044 | 0.0227 | 1.6448 |
| UPT, 200 k steps | 0.0260 | 0.0448 | 0.0101 | 0.0040 | 0.0212 | 1.6732 |
| **3-model ensemble** | **0.0237** | **0.0419** | **0.0094** | **0.0041** | **0.0198** | **1.7038** |

Inference is 61 ms/case for the ensemble, so a 600-case test set takes ~37 s of the 900 s
budget, and the zip is 73 MB of the 512 MiB cap.

**The binding constraint is now geometry generalisation, not fitting.** The best single model
scores 0.0077 mean rel L2 on geometries it trained on against 0.0212 on unseen ones — 175%
worse, up from 38% at 25 k steps. Long training cut training error ~3× while held-out error
barely moved, so further training is close to exhausted. More *geometries* is the remaining
lever: the full UniFoil release has ~34,800 airfoils against the 1600 used here, and since
only the 4 target fields are kept, the transonic slice would cache to ~20–25 GB regardless of
the 1.6 TB raw size.

## Architectures

Both live on this branch, selected by `Config.arch` and registered in
[`gaot/arch.py`](gaot/arch.py). They share the featurisation, conditioning, physics-tied
heads, split, loss, training loop and export path, so a comparison isolates exactly one
variable: **what the latent representation is.**

| | `gaot` ([`model.py`](gaot/model.py)) | `upt` ([`upt.py`](gaot/upt.py)) |
|---|---|---|
| latent | regular grid in body-fitted `(s, η)` | unordered set of N tokens |
| encode | multiscale scatter-pool into grid cells | perceiver cross-attention from learned queries |
| process | ViT over the grid | transformer over the token set |
| decode | local 3×3 stencil | global cross-attention to all tokens |

The trade is locality against freedom: GAOT's latent is pinned to physical space so a
query only reads its own neighbourhood (good for keeping a shock sharp, but resolution is
fixed by the grid); UPT's is unanchored and globally read, so capacity can go where the
physics is hard rather than where the mesh happens to be fine — at the risk of smearing
fronts through a global bottleneck.

UPT's hierarchical **supernode pooling is deliberately omitted**: it exists to make
encoding tractable at 10⁶–10⁸ mesh points, and at ~25 k the perceiver can attend to the
cloud directly. Adding it would buy compute we don't need at the cost of approximation
error — the same reasoning the handoff applied to AB-UPT's scaling machinery (§5).

Adding a third architecture means a new model file plus one entry in `arch.py`.

## Layout

```
gaot/bodyfit.py       body-fitted (s, eta) coordinates from a bare point cloud
gaot/preprocess.py    46 GB of CGNS -> ~2 GB fp16 cache        (~3.5 min, once)
gaot/data.py          GPU-resident tensors, split by airfoil, mirror augmentation
gaot/model.py         the GAOT network and its physics-tied heads
gaot/upt.py           the UPT variant (reuses GAOT's blocks, conditioning and heads)
gaot/arch.py          architecture registry used by the trainer and the exporter
gaot/losses.py        relative L2 - the competition metric, used directly as the loss
gaot/train.py         training loop, EMA, checkpointing
gaot/evaluate.py      full-field held-out scoring
gaot/numpy_forward.py torch-free forward pass for the submission fallback (GAOT)
gaot/numpy_upt.py     ... and for UPT
gaot/export.py        -> submission.zip, architecture-aware
tools/check_submission.py   offline validator
tools/overnight.py    two long GAOT runs, export the best
tools/train_upt.py    the matched UPT run, export the best of all architectures
```

## Running it

```bash
conda activate airfoil_challenge          # torch 2.13+cu130, pyvista, scipy, pandas
python -m gaot.preprocess                 # builds cache/ (~3.5 min)
python -m gaot.train --steps 25000 --tag gaot_v1
python -m gaot.export checkpoints/gaot_v1_best.pt
python tools/check_submission.py submission_build/submission.zip
```

Or just run the notebook, which does the same and plots as it goes.

## Why this design

Three properties of the data do most of the work; all three are demonstrated in
section 1 of the notebook.

- **`Cp` and `Pressure` are the same field.** `Cp = (P−1)/(0.5·γ·M∞²)` holds to machine
  precision, so one head predicts both and they cannot disagree. Because
  `‖P‖/‖P−1‖ ≈ 4.6`, the pressure family carries most of the score.
- **`Temperature` rides on `Mach`.** Total temperature is conserved, so the isentropic
  relation is already accurate to ~1% and only needs a small learned correction.
- **The geometry is in `coords`.** The mesh is a structured O-grid whose innermost ring
  *is* the airfoil surface, so the exact shape is recoverable at test time. The 30-d modal
  code — whose slots mean different things for FT (14 real coefficients) and NLF (30) —
  is demoted to an auxiliary input and randomly dropped during training.

The mesh is also uniform in `log10(wall distance)`, which is why the latent grid is laid
out in `(s, eta)`: it is a coarsening of the CFD mesh rather than an arbitrary box.

## Test-time robustness

The evaluator hands over a bare point cloud with no ordering guarantee, and a model that
silently assumed mesh order would score near zero with nothing else flagging it. So
`bodyfit.py` has a structured fast path that is *geometrically validated* (it holds on
2000/2000 geometries) plus a spoke-decomposition fallback, and the emitted features are
per-point functions of the cloud as a set. `check_submission.py` asserts this by permuting
`coords` and requiring the output to permute identically.

`submission.py` is generated by embedding the live module sources, so the shipped
featuriser is provably the one the weights were trained against. It uses torch/GPU when
importable and a pure-NumPy forward pass otherwise — the sandbox promises GPU access but
never promises torch.

Two limitations worth knowing:

- **The fallback surface reconstruction is not exact everywhere.** Measured on 80 random
  geometries it reproduces the fast path exactly for ~88%, lands within 0.002 in `eta`
  (a few percent of one latent cell — no practical effect) for another ~11%, and genuinely
  mis-reconstructs about 1%, always NLF sections with a tight trailing edge. This only
  matters if the evaluator permutes `coords`; the fast path is exact and is what all 2000
  dataset geometries take.
- **The NumPy path is correct but slow.** It agrees with torch to ~1e-6, but at 2.4 s/case
  it would need ~1440 s for 600 cases, over the 900 s budget. It is insurance against a
  missing package, not a full substitute for the torch path on a large test set.

## Where the remaining score is

Mach and Cp are essentially the whole metric, so every further point comes from sharpening
those two:

1. **Sobolev / gradient loss** on Cp and Mach along the `(wrap, radial)` axes — the one
   piece of the plan not yet implemented, because training samples points at random and so
   has no finite-difference neighbours. Sampling structured tiles instead would enable it
   and attacks shock blur directly.
2. **Ensembling** 3–4 seeds — reliably 10–20% error reduction, and the zip has room.
3. **Longer schedule / larger latent grid** — the held-out score was still climbing when
   the 25 k-step cosine ran out.
