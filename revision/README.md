# Neurocomputing revision reproducibility

This follow-up accompanies *Should momentum survive a task switch? A controlled
study of block-orthogonal classifiers*. The dated experiment design and
MNIST calibration addendum are in [PROTOCOL.md](PROTOCOL.md).

## Reconstruct the reported numbers

Use Python 3.12.1 with NumPy 1.26.4, pandas 2.3.3, SciPy 1.13.1 and Matplotlib
3.10.8. Fresh MLP training additionally uses PyTorch 2.14.0+cpu. The reference
runs used Windows 11, a single thread per job and float64 for geometric kernels.
The MLP used deterministic float32 CPU operations under PyTorch.

From the directory containing this README, run the following with assertions enabled.

```sh
python report.py --results results --manuscript reconstructed
```

The report reconstructs paired effects, pointwise intervals, diagnostics, and
figure and table inputs. Use a copy of the evidence directory to retain the
original generated summaries byte for byte. It checks all recorded archived
entry, step-4, step-16 and step-32 probe counts and denominators for carry, reset
and the original projection against the v1.0.0 release. It also checks complete
seed-switch pairs and identical archived trajectories across the two MNIST
calibration runs. The reproduction reads CSV or compressed CSV evidence.

## Rerun training

Use the base repository's verified provider files and prepared panels. From the
base repository root, if acquisition is needed, run the following command with
the directory that should contain `Data`.

```sh
python prepare_data.py --data /path/to/data-root --download uci-gas-drift uci-beijing-air mnist-rotated
```

Run the follow-up from this directory. Each destination must be new.

```sh
python run.py uci-gas-drift --data /path/to/data-root --output new-results/replay/uci-gas-drift
python run.py uci-beijing-air --data /path/to/data-root --output new-results/replay/uci-beijing-air
python run.py mnist-rotated --data /path/to/data-root --output new-results/replay/mnist-rotated
python run.py mnist-rotated --balance-digits --data /path/to/data-root --output new-results/balanced/mnist-rotated
python run.py mlp --data /path/to/data-root --output new-results/mlp
python report.py --results new-results --manuscript reconstructed-from-training
```

The geometric runs use checkpoints, split definitions and the original first 32
batches from v1.0.0. Restored checkpoint fingerprints and those batch
fingerprints must match exactly. Archived predictions at the original probe
steps must also match exactly. The restored carry trajectory at step 32 is
checked to numerical tolerance against the original kernel rerun on the same
machine. A portable bitwise endpoint match across BLAS implementations is
outside the verification scope. For the full-resolution MLP, the v1.0.0
episode definitions supply image memberships and rotations. Calibration uses the
historical fit and probe only. The scientific endpoints are conditional on the
given streams and held-out rows. All new contrasts are exploratory.

- `curves.csv[.gz]` and `retention.csv[.gz]` contain integer correct counts and denominators.
- `diagnostics.csv[.gz]` contains candidate gradient--moment alignment, projection ratios, trigger activity and tangent step norms.
- `calibration.csv` and `rates.json` record the historical search and selected rates.
- `contrasts.csv`, `diagnostic_summary.csv` and `alignment.json` summarize the run.
- `COMPLETE` records successful completion of the numerical invariants.
