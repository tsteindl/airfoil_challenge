# Banked submissions

Every file here has passed `tools/check_submission.py` in full. They are never overwritten -
a new build gets a new filename - so there is always a known-good zip to upload while work
continues.

`submission_build/submission.zip` is a copy of the current best; it *is* overwritten.

| file | contents | held-out score | size |
|---|---|---|---|
| **`ens3_1.7038.zip`** | **ensemble: `gaot_long_s0` + `gaot_long_s1` + `upt_long_s0`, outputs averaged** | **1.7038** | 72.9 MB |
| `upt_single_1.6732.zip` | single UPT model, `upt_long_s0` | 1.6732 | 26.4 MB |

Held-out score = **all 1200 cases on the 400 unseen geometries**, full field, the evaluator's
own formula, measured *through the packaged submission* (`check_submission.py --n-cases 1200`),
not from the training loop. For the ensemble that agrees with an independent in-Python
evaluation to 0.0002, so fp16 weight storage costs nothing measurable.

Scores quoted on smaller samples are noticeably noisier - the same ensemble reads 1.6287 on
40 cases and 1.6761 on 250. Use the 1200-case number when comparing.

| field | ens3 rel L2 | upt single |
|---|---|---|
| Mach | 0.0237 | 0.0260 |
| CoefPressure | 0.0419 | 0.0448 |
| Pressure | 0.0094 | 0.0101 |
| Temperature | 0.0041 | 0.0040 |

## Runtime

The ensemble runs 3 forward passes per case: **61 ms/case on GPU**, so ~37 s for a 600-case
test set against the 900 s budget. Featurisation (`bodyfit`) is computed once and shared
across members.

The torch-free fallback costs 5.9 s/case (~3560 s for 600 cases), which is over budget. It
exists so a sandbox without torch degrades instead of scoring zero, and for the single-model
zip it is 3x cheaper. If you ever suspect the sandbox lacks torch, upload
`upt_single_1.6732.zip` instead.

## Rebuilding

```bash
python -m gaot.export checkpoints/upt_long_s0_best.pt                  # single model
python -m gaot.export checkpoints/gaot_long_s0_best.pt \
                      checkpoints/gaot_long_s1_best.pt \
                      checkpoints/upt_long_s0_best.pt                  # ensemble
python tools/check_submission.py submission_build/submission.zip --n-cases 1200 --skip-numpy
```
