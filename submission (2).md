# Airfoil Challenge: Submission and Grading

## Submission format

Upload a single `.zip` file containing exactly two files at the zip root:

```text
submission.py
checkpoints.npz

```

No folders and no additional files are allowed.

```text
my_submission.zip
├── submission.py
└── checkpoints.npz

```

Required Python interface

Your submission.py must define:

```python
def load_checkpoint(path: str):
    ...

def predict(state, coords, case_features, geometry_features):
    ...

```

The evaluator calls:

```python
state = load_checkpoint("/submission/checkpoints.npz")

prediction = predict(
    state,
    coords,
    case_features,
    geometry_features,
)
```

Input shapes

For one CFD case, the evaluator provides:

```text
coords:             shape (n_cells, 2)
case_features:      shape (5,)
geometry_features:  shape (30,)
```

If you concatenate all inputs pointwise, the input dimension is 37:

Your prediction must have shape:

```text
(n_cells, 4)
```

Input feature meanings

### coords

Cell center coordinates:

```text
x, y
```

### case_features

Raw operating-condition features:

```python
[
    is_FT,
    is_NLF,
    mach,
    aoa,
    reynolds,
]
```

Example:

```text
FT case:  [1, 0, mach, aoa, reynolds]
NLF case: [0, 1, mach, aoa, reynolds]
```

No normalization is applied by the evaluator. Normalize these inputs inside your own model pipeline if needed.

### geometry_features

A 30-dimensional geometry coefficient vector is passed. For the FT geometries with fewer available coefficients, missing entries are zero-padded.

Output fields

Your prediction must contain the following 4 scalar fields in this exact order:

```python
prediction[:, 0]  # Mach
prediction[:, 1]  # CoefPressure
prediction[:, 2]  # Pressure
prediction[:, 3]  # Temperature

```

Evaluation set

The hidden/test dataset consists of both FT and NLF geometries. Each selected geometry contributes multiple CFD operating cases.

Scoring

For each test case and each target field, the evaluator computes relative L2 error:

```text
relative_l2 = ||prediction - ground_truth||_2 / ||ground_truth||_2
```

Field errors are averaged over. Then the final mean relative L2 is computed:

```python
mean_relative_l2 = mean([
    Mach_relative_l2,
    CoefPressure_relative_l2,
    Pressure_relative_l2,
    Temperature_relative_l2,
])

```

Your score score is:

```python
score = -log10(mean_relative_l2)
```

Higher is better.

Submissions run in an isolated container.

Limits:

```text
Prediction timeout:       900 seconds
Outer sandbox timeout:    1020 seconds
Max upload zip size:      512 MiB

```

The sandbox has:

```text
CPU access
GPU access
No network access
No access to Airfoil geometry IDs
```