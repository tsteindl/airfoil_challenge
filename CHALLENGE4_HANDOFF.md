# Challenge 4 — Airfoil Field Surrogate · Handoff / Rundown

> Self-contained summary of everything decided in planning, so work can continue on the
> workstation (with the real data). Nothing here has been implemented yet — this is the plan.
> Companion visual explainer: **`airfoil_challenge_explainer.html`** (open in a browser).

---

## 1. What the challenge is

Build a **field surrogate** for 2-D transonic airfoil CFD (UniFoil subset, NeurIPS 2025).
A slow RANS solver maps `(airfoil shape, flight condition) → steady flow field`. We learn that
map and reproduce the field in one fast forward pass.

- 6000 cases, 2000 geometries (1000 FT + 1000 NLF), 3 flight conditions per geometry.
- Regime: Mach 0.75–0.85 (**transonic → shocks**), AoA −2…6°, Reynolds 1e6–1e7.
- Steady **RANS** (Spalart–Allmaras) mean fields — no time axis. Deterministic function to learn.

## 2. The exact task (submission contract)

From `airfoil_challenge/submission (2).md` and `airfoil_challenge/grading.txt`.

Ship a `.zip` with **`submission.py` + `checkpoints.npz`** exposing:

```python
def load_checkpoint(path) -> state
def predict(state, coords, case_features, geometry_features) -> prediction  # (n_cells, 4)
```

**Inputs** (per case, no normalization applied by the evaluator):
- `coords`            `(n_cells, 2)`  — cell-center x, y (the query points).
- `case_features`     `(5,)`          — `[is_FT, is_NLF, mach, aoa, reynolds]` (raw).
- `geometry_features` `(30,)`         — modal shape code. **FT has 14 real coeffs, zero-padded to 30; NLF has 30.**

**Output** `(n_cells, 4)`, in this exact order:
`[:,0]=Mach  [:,1]=CoefPressure(Cp)  [:,2]=Pressure  [:,3]=Temperature`

**Sandbox:** CPU+GPU, **no network**, no airfoil IDs. Limits: **900 s** per prediction,
**1020 s** outer, zip **≤ 512 MiB**.

**What you do NOT get at test time:** the mesh/point-cloud connectivity, the surface `.dat`
points, wall distance, or the CL/CD. Geometry arrives only as the 30-value code + the flat coords.

## 3. How it's scored

```text
relative_l2 = ||pred - truth||_2 / ||truth||_2        # per field
mean_rel_l2 = mean over the 4 fields
score       = -log10(mean_rel_l2)                     # higher is better
```

Grading (linear in score between the anchors):

| progress | score | ≈ mean rel L2 |
|---|---|---|
| fail floor | **< 0.70** → grade 0 | > ~20% |
| 0%  | 0.70 | ~20% |
| 25% | 0.95 | ~11% |
| 50% | 1.20 | ~6% |
| 75% | 1.45 | ~3.5% |
| 100% | **1.70** | **~2%** |

**Log scale ⇒ each further grade point ≈ halving the error.** The last push to ~2% is the expensive one.

## 4. Key facts that shape the model

1. **Cp and Mach dominate the score.** They carry the shock and most spatial variation.
   Pressure & Temperature sit near the constant freestream value → large `||truth||`
   denominators → they land ~1% almost for free and drag the mean down.
   → **Full marks needs Cp ≈ Mach ≈ ~3% each**, not all four at 2%. Spend effort on Cp/Mach.
2. **Shocks are the crux.** Near-discontinuities in Cp/Mach whose position moves with shape and
   condition. Smooth operators blur them; blur is squared into the dominant error. (UniFoil paper:
   shock-free ~4%, shock-heavy ~13% rel-L2.)
3. **Geometry is a modal code, not a mesh.** The shape is the 30-d code (+ implicitly the coord
   distribution: the inner O-grid ring IS the surface). So this is a **conditioned field
   regression**, not a surface-mesh-operator problem.
4. **FT/NLF asymmetry.** FT (14 coeffs) and NLF (30 coeffs) are **different modal bases** — slot
   `i` means different things. The single zero-padded 30-vector mixes two languages.
5. **No leakage in your local split.** Each airfoil has 3 cases. The hidden test uses **unseen
   geometries**, so split **by airfoil (group)**, keeping all 3 cases on the same side. Splitting
   by case measures the easy task and overestimates your score.

## 5. Chosen approach (decisions locked)

- **Single baseline model = GAOT-style operator** (Geometry-Aware Operator Transformer). It's the
  challenge hint, lowest-effort of the operator family at ~25k points, and geometry-aware.
  Template (Lecture 10 "converged architecture"): **encode → process → decode**.
  - **Encode:** query `coords` (+ Fourier features) → a small set of latent tokens (GAOT
    multiscale graph/token compression), conditioned on `[case(5), geom(30)]`.
  - **Process:** a few transformer blocks over the latent tokens (global coupling: shock ↔ far
    field) — cheap because it acts on compressed tokens, not all ~25k points.
  - **Decode:** cross-attention from each query coord back to nearby latent tokens → 4 fields.
- **No separate MLP baseline** (user's call). A plain pointwise conditioned MLP
  `[x,y,case,geom]→4` remains a ~1-hour **reserve fallback** if GAOT stalls in the sandbox.
- **Ruled out:** topology optimization (wrong problem — that's inverse *design*; we predict flow
  for *given* shapes) and a full differentiable RANS solver (compressible RANS + SA is far stiffer
  than lecture PDEs; with 6000 labels a data-driven operator wins). Bitter Lesson (L11) agrees.

### Is (AB-)UPT better than GAOT here? — the answer to the open question
UPT, AB-UPT, GAOT are the **same family** (encode shape → small latent → decode fields). AB-UPT is
the most *task-native* (built for geometry→aerodynamic-field surrogates) **but its advantage is
scale (10^6–10^8 cells)** and we're 40–4000× below that. So it will **not** decisively beat a
well-built GAOT *because of architecture*. With only 6000 samples and a 30-d code, the bottleneck
is **shock handling + geometry conditioning + loss design**, not the backbone. → Build GAOT well
first; AB-UPT is a "won't hurt, won't leap" option, not a free win. Don't invoke AB-UPT's scaling
machinery (dormant at 25k points).

## 6. Geometry conditioning + FT/NLF (design detail)

- Don't feed the raw zero-padded 30-vector to one shared dense layer. Use **two adapters →
  shared embedding**: `enc_FT` (14→d), `enc_NLF` (30→d), routed by the regime flag, both writing a
  common `e_g ∈ R^d`. Standardize the code yourself, **per regime** (evaluator does no norm).
- **One model, shared flow processor** (physics is identical across families; only the geometry
  adapter is regime-specific — keeps all 6000 cases training the shared physics).
- **High-value feature: self-computed wall / signed distance** per query point, from `coords`
  alone at test time (identify the inner surface ring). Best single physical feature for
  boundary-layer + shock structure — but validate the surface-ring detection first.

## 7. Shock strategy (where the score is won)

1. **Fourier / positional features on (x,y)** — defeat spectral bias / blurred fronts; tune max freq.
2. **Gradient (Sobolev/H1) loss** on ∇field, not just values — sharpens fronts.
3. **Match loss to metric:** per-field normalized; balance the 4 so easy Pressure/Temp don't
   dominate over hard Cp/Mach; optional mild high-|∇| upweighting.
4. **Locality on decode:** query cross-attention to *nearby* latent tokens + density-following
   tokens (capacity near the wall). Avoid a single global bottleneck (smears shocks — the paper's flaw).
5. **Perturbation targets** for Pressure/Temperature (deviation from freestream) to free capacity.

## 8. Hard parts (watch-list)
1. Shock near-discontinuity (moving). 2. Two shape bases zero-padded into one vector.
3. Geometry as code + bare point cloud (no mesh). 4. Generalize to unseen shapes.
5. Sandbox limits (900 s, 512 MiB, no net). 6. Log-scale wall (each grade point ≈ halve error).

## 9. Open threads (not yet reasoned through — do next)
- **Compute & sandbox budget:** confirm GAOT token compression keeps ~25k-point inference under
  900 s / 512 MiB; estimate training cost over 6000 cases on the workstation GPU.
- **Data & training setup:** group-by-airfoil split, points sampled per step, normalization stats,
  validation protocol; how much of the 46 GB is actually needed in memory.
- **Wall-distance feature:** robust surface-ring detection from coords alone.

## 10. Working with the real data (on the workstation)

Dataset is ~46 GB (mostly CGNS). Reconstruct per the notebook:
```bash
cd /path/to/archive_parts
sha256sum -c SHA256SUMS.txt
cat airfoil_challenge_dataset.tar.part-* > airfoil_challenge_dataset.tar
tar -xf airfoil_challenge_dataset.tar
```
Then set `DATA_ROOT` in `airfoil_challenge_dataset.ipynb` to the extracted dir.
Loading helpers are in `dataset_helpers/` (`read_manifest`, `case_path`,
`load_simulation_from_path`, `load_geometry_coefficients`, `modal_code`, …). `manifest.csv` is the
navigation file (one row per case → geometry, condition, file paths). CGNS is loaded via PyVista;
fields are cell-centered arrays; targets we need are Mach, CoefPressure, Pressure, Temperature.

**Note:** the explainer's field heatmaps are *illustrative* (physically shaped), not solver output.
The airfoils in it are real (RAE 2822 for FT, NASA NLF(1)-0416 for NLF). Once the real data is
extracted, we can swap in genuine field/geometry plots.

## 11. Viewing the explainer over SSH

`airfoil_challenge_explainer.html` is fully self-contained (inline CSS/JS, system fonts, no
network). Options:
- **Simplest:** open the file in a browser on your *local* laptop (it's in the synced repo).
- **From the workstation over SSH:** from the repo root run `python -m http.server 8000`, then on
  your laptop `ssh -L 8000:localhost:8000 user@workstation` and browse `http://localhost:8000/airfoil_challenge_explainer.html`.
- Needs a reasonably modern browser (uses `color-mix()` and canvas).

## 12. File map (repo root)
- `airfoil_challenge_explainer.html` — visual explainer (this handoff's companion).
- `CHALLENGE4_HANDOFF.md` — this document.
- `airfoil_challenge_dataset.ipynb` + `dataset_helpers/` — dataset notebook and loading helpers.
- `submission (2).md`, `grading.txt` — the submission contract and grading.
- `NeurIPS-2025-unifoil-*.pdf` — the dataset paper (its ML baseline: CNN autoencoder + MLP on the
  O-grid-unwrapped Cp; ~4–13% rel-L2 on Cp, worst at shocks).
- `../hints.txt` — the model hint (GAOT / hierarchical transformer).
