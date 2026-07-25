# GAOT run log

Val split is **by airfoil** (unseen geometries), scored on every cell.

| tag | steps | params_M | val_score | Mach | CoefPressure | Pressure | Temperature | minutes | notes |
|---|---|---|---|---|---|---|---|---|---|
| gaot_v1 | 25000 | 12.54 | 1.5568 | 0.0359 | 0.0571 | 0.0128 | 0.0053 |  | latent 32x128, np=12288, mirror aug, metric loss |
| gaot_long_s0 | 200000 | 12.54 | 1.6447 | 0.0273 | 0.0482 | 0.0108 | 0.0044 |  | overnight long run, seed 0, same arch as gaot_v1 |
| gaot_long_s1 | 200000 | 12.54 | 1.6272 | 0.0282 | 0.0504 | 0.0113 | 0.0045 |  | overnight long run, seed 1, same arch as gaot_v1 |
| upt_long_s0 | 200000 | 14.26 | 1.6509 | 0.0271 | 0.0474 | 0.0107 | 0.0042 |  | UPT, duplicate concurrent run (see note); checkpoint overwritten, weights lost |
| upt_long_s0 | 200000 | 14.26 | 1.6732 | 0.026 | 0.0448 | 0.0101 | 0.004 |  | UPT: perceiver latent set + global cross-attn decode; matched to GAOT runs |
| **ens3** | - | 39.34 | **1.7038** | 0.0237 | 0.0419 | 0.0094 | 0.0041 |  | average of gaot_long_s0 + gaot_long_s1 + upt_long_s0; no extra training |

## Notes

**The two `upt_long_s0` rows are two concurrent runs of the same config, not a typo.** A stale
watcher process survived a `kill` of its parent shell, so two `train_upt.py` processes started
when the GAOT runs finished. They raced on the same checkpoint path; the surviving weights are
the 1.6732 run (verified by reloading and re-evaluating every checkpoint - all match their
stored scores exactly, nothing was corrupted). The 1.6509 weights are gone.

Unintended benefit: two same-seed runs diverging (flash-attention backward is
nondeterministic) gives a run-to-run spread of ~0.02 in score, which is the yardstick for
reading the GAOT-vs-UPT difference below.

**Architecture comparison**, matched on steps/batch/points/LR/schedule/seed, params within 15%:

| arch | seeds | scores | mean |
|---|---|---|---|
| gaot | 2 | 1.6447, 1.6272 | 1.636 |
| upt | 2 | 1.6732, 1.6509 | 1.662 |

UPT is ahead by ~0.026 with a within-architecture spread of ~0.02 - a real but modest edge,
about one spread wide. Suggestive, not settled, on 2 samples each.

**Generalisation is the binding constraint.** For `upt_long_s0`: 0.0077 mean rel L2 on seen
geometries against 0.0212 on unseen - **175% worse**, up from 38% for the 25k-step `gaot_v1`.
Long training cut training error ~3x while held-out error barely moved. Further training is
close to exhausted; more *geometries* is the remaining lever.
