# GAOT run log

Val split is **by airfoil** (unseen geometries), scored on every cell.

| tag | steps | params_M | val_score | Mach | CoefPressure | Pressure | Temperature | minutes | notes |
|---|---|---|---|---|---|---|---|---|---|
| gaot_v1 | 25000 | 12.54 | 1.5568 | 0.0359 | 0.0571 | 0.0128 | 0.0053 |  | latent 32x128, np=12288, mirror aug, metric loss |
