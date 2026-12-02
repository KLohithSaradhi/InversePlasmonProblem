# 100-electron FastMap run with the paired-response backend

The user approved running the saved best 10-electron FastMap configuration with
the faster, algebraically equivalent forward evaluator. The reference-backend
single run was stopped; its logs, results-to-date and checkpoints are preserved.
Do not resume that superseded run unless requested.

The new run keeps susceptibility distance at frequency 0.1, 16 evaluations per
round, pool 32, four starts, embedding dimension 3, k=8, seed 46 and a budget of
256 objective evaluations. The unit box, 0.05 spatial grid, fixed 100-electron
target (seed 123), physical parameters, gamma=0.01, 6,001-frequency grid over
0.1–30 and peak-assignment loss are unchanged. MSE is analysis-only. The final geometry
is independently recomputed at 48,001 frequencies.

The only numerical configuration change is
`problem.spectrum_backend = "paired"`. This option is serialized in the resolved
problem config and checkpoint identity. The default remains `reference` for
existing configs. The paired path is used for target generation, objective
spectra, final verification and the fine-grid check. Susceptibility distance
continues using its original response calculation.

## Evaluator

`problems/plasmon/paired_response.py` contains the `PairedResponse` evaluator,
validated first in the electron-count visualization notebook. It prepares the
real Hamiltonian eigensystem once per geometry, pairs i→j and j→i transitions,
uses real matrix products for the real/imaginary response parts, and computes
only the dielectric eigenvalues needed for FirstEELS. All nonzero
finite-temperature transitions are included. Transition products are cached
when small enough and otherwise processed in bounded blocks. Precision remains
float64/complex128. Positive gamma is required for this backend.

Production validation recomputed the target and three previously evaluated
100-electron geometries, comparing every peak-loss component, peak counts,
strict recall and MSE against their committed reference-backend records.
The input geometries, spectra, timing samples and validation source are retained
in `outputs/paired_backend_validation_20261128/`. A separate miniature launch
interrupted and resumed the paired backend: 128 evaluations, 32 restored
objective values, a fine-grid check and saved plots. All 95 tests passed.

The original and paired floating-point summation orders differ. They agree to
numerical tolerance; exact optimizer trajectories are not promised on numerical
ties. For a consistent run, the paired experiment starts fresh at the same seed.
Reference-backend cached values are not relabeled or mixed into its objective
history. Backend/source fingerprints deliberately reject incompatible recovery.

## Run and ETA

[Executable config](../../runs/algorithm_100_best_paired.json) ·
[Launcher plan](../../runs/algorithm_100_best_paired_plan.json).

[Run directory](../../outputs/algorithm_100_best_paired_20261128/) ·
[Live progress and ETA](../../outputs/algorithm_100_best_paired_20261128/heartbeat.json) ·
[State/phase timings](../../outputs/algorithm_100_best_paired_20261128/run.json).

Initial estimate: **4–5 hours**, including the 48,001-frequency verification,
assuming uninterrupted compute. The conservative initial calibration is 60
seconds per full spectrum; live ETA switches to a rolling median of actual
uncached objective times. The machine must remain running. One physical CPU and
one Torch/BLAS thread are used; elapsed time can vary with geometry and host load.

The code, inputs, dependencies' source and tests are frozen in the adjacent
`..._runtime/` directory. Per-evaluation peak/MSE details, per-phase and objective
timings, source/library provenance and SQLite caches are logged. The final
report, spectrum/layout/loss figure and timing/MSE plots are generated
automatically. A 48-hour guard bounds this single experiment.

Launch another fresh copy:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.single_algorithm_run \
  --launch --plan runs/algorithm_100_best_paired_plan.json \
  --output outputs/algorithm_100_best_paired_new
```

Stop the current paired run:

```bash
touch outputs/algorithm_100_best_paired_20261128/STOP
```

After the process exits, resume its frozen runtime and compatible checkpoints:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.single_algorithm_run \
  --launch --resume --output outputs/algorithm_100_best_paired_20261128
```

Resume preserves completed optimization work and replays saved metrics. An
unfinished spectrum and target generation may be recomputed. The fine-grid
phase restarts if interrupted. Previous attempts and their timings remain
archived separately. Use this output path when resuming the paired experiment.
