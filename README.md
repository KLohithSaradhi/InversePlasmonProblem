# Inverse plasmon problems and solvers

Open [explore.ipynb](explore.ipynb) to inspect forward-model symmetries and a
nine-electron pair with the same unordered distance list but different geometry.
The notebook includes configuration plots, graph checks, spectra, and intermediate matrices.

Problem physics/constraints and optimization algorithms now live separately:

```text
runs/                           # All versioned input configs
  fastmap_grid.json             # Current 10-electron solver experiment
  fastmap_grid_100.json         # 100-electron problem with a seeded target
  fastmap_downsampled.json      # Sampled-spectrum distance, fraction 0.1
  fastmap_downsampled_smoke.json # Bounded 16-evaluation validation run
  distance_dataset.json         # Dataset generation settings
outputs/                        # One self-contained directory per FastMap run
problems/
  base.py                       # Black-box problem contract
  plasmon/
    forward.py                  # Forward equations and intermediate matrices
    problem.py                  # Geometry, grid occupancy, sampling, objectives
solvers/
  base.py                       # Shared scalar-search result
  random_search.py              # Feasible-sampling baseline, including grids
  staged_reconstruction.py      # Existing continuous reconstruction experiment
FastMapSolver/
  distance.py                   # Cached susceptibility or sampled-spectrum distance
  sampling.py                   # Mixed local/relocation/restart proposals
  optimizer.py                  # Grid adapter for the external FastMapBBO search
  run_io.py                     # Config snapshots, logs, metadata, artifacts
  plot_runs.ipynb               # plot_run(output_directory)
explore/
  fastmap_distance/
    generate.py                 # Dataset command
    dataset.py                  # Storage, resume, and lazy loading
    validate.py                 # Dataset audit
    data/                       # Generated arrays and provenance (Git-ignored)
```

The [distance experiment](explore/fastmap_distance/README.md) contains the
generation/storage workflow requested for studying FastMap distance functions.
Both `forward.py` and `inverse.py` remain compatibility entry points, so the
existing commands and imports continue to work. New forward code can import
from `problems.plasmon.forward` directly.

`PlasmonProblem` exposes `sample(seed)`, `spectrum(candidate)`, and
`evaluate(candidate)` (spectrum MSE when a target is supplied). Candidates are
flat real coordinate vectors; the problem validates and reshapes them to the
dimension-by-particle layout. A grid problem enforces both intersections and
one particle per site. Random search uses these constraints directly. The staged
solver supports continuous geometry; its shared interface rejects a grid problem
rather than rounding coordinates. `FastMapSolver/` now supplies the complex
Frobenius distance between first-frequency susceptibility matrices or raw RMSE
between downsampled FirstEELS spectra, with canonical occupancy keys and signature
caching. Set `solver.distance` to
`{"type": "downsampled_spectrum", "fraction": 0.1}` to compute 10 of 100 frequencies
for the embedding distance while retaining the full-spectrum objective. Its mixed grid sampler and
hierarchical search adapter are registered as `get_solver("fastmap")`.
See [FastMapSolver/README.md](FastMapSolver/README.md) for configuration and
`conda run -n torch python -m FastMapSolver` for the runnable example.

Run a config and inspect its generated directory:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json
```

The command prints a unique `outputs/run_<config-name>_<timestamp>_<id>/` path.
That directory contains the exact config copy, effective defaults, metadata,
live logs/loss records, results, and `summary.png`. Choose a particular new
directory with `--output-dir outputs/run_experiment_a`. Edit problem parameters
under `problem` in the run config. See [runs/README.md](runs/README.md) for inputs
and [FastMapSolver/plot_runs.ipynb](FastMapSolver/plot_runs.ipynb) to plot a saved
directory without rerunning the solver.

```python
from problems.plasmon.problem import PlasmonProblem
from solvers import get_solver

# Config needs n_points, n_dimensions, bounds, frequencies, physical, and a target.
problem = PlasmonProblem.from_config(problem_config)
result = get_solver("random_search")(problem, evaluation_budget=100, seed=42)
```

Dependencies are declared in `pyproject.toml`; the existing `torch` conda
environment can run the examples without installation. Optional plotting uses
Matplotlib. Run all checks from the repository root:

```bash
conda run -n torch python -m unittest discover -v
```

## Existing continuous reconstruction experiment

This experiment seeks any point configuration whose **FirstEELS spectrum**
matches a target on the supplied frequency grid. Synthetic targets use the
same `forward.py` equations as the inverse experiment. The equations' physical
interpretation as literal electron coordinates is not established by this fit.

Run the included three-point experiment:

```bash
conda run -n torch python inverse.py runs/staged_reconstruction.json --output results_inverse.json
conda run -n torch python plot_inverse.py results_inverse.json --output results_inverse.png
```

`runs/staged_reconstruction.json` specifies the particle count, dimension, optional bounds,
initialization seed, frequency grid, all physical parameters, and solver settings.
The example uses `gamma=0.1` and 32 frequencies to keep the first experiment small.
The larger existing forward examples are not inverse-solver defaults.

Use `target_positions` to generate a target with `forward_pass`. Those coordinates
are used only to generate the spectrum; they are never supplied to a reverse
stage. Alternatively, replace `target_positions` with `target_spectrum`, an array
of FirstEELS values in exactly the supplied frequency order. Supply exactly one.
An explicit `frequencies` array takes precedence over `frequency_range` and
`frequency_resolution`. Initial coordinates are random unless `initial_positions`
is supplied as a dimension-by-particle array.

## What one iteration does

1. Compute the actual forward spectrum from the current coordinates. Set
   `temporary_target = current + (target - current) / delta_divisor` and freeze
   that target for the entire reverse sweep.
2. **Eigenvalues:** optimize complex dielectric eigenvalues so their FirstEELS
   values approach the temporary target, at every frequency.
3. **Dielectric matrices:** optimize complex matrices to approach those eigenvalues.
   Eigenvalues are matched by descending magnitude, as in `forward.py`; this
   correspondence can change abruptly at magnitude crossings. Matrices retain
   the forward model's uniform-vector eigenmode, `epsilon @ ones = ones`.
4. **Coulomb matrix and susceptibilities:** jointly fit one real symmetric Coulomb
   matrix shared by all frequencies and complex symmetric susceptibilities to
   `epsilon = I - V @ chi`. The Coulomb diagonal is fixed at `u0 / epsilon_b`;
   its off-diagonal entries are positive for nonzero electron charge. Susceptibility
   matrices annihilate the uniform vector.
5. **Distances and Hamiltonian:** fit positive pairwise distances so the resulting
   Coulomb matrix and Hamiltonian-derived susceptibilities approach the previous
   stage's outputs. The Hamiltonian eigensystem, occupations, and susceptibilities
   are recomputed using the forward equations. The two normalized fitting losses
   receive equal weight. These distances need not yet be realizable in the requested
   dimension.
6. **Coordinates:** optimize coordinates to fit those distances. Apply coordinate
   bounds if supplied. This stage uses distance error, not spectrum error.
7. Recompute the full forward spectrum at the proposed coordinates and at
   `backtracking_steps - 1` successively halved coordinate displacements. Accept
   the candidate with the lowest error against the **original target**, only if
   it improves the current configuration. Otherwise report `stalled`.

This is stage-by-stage gradient fitting, not an exact inverse. No direct gradient
of spectrum error updates the coordinates. Every sweep starts again from the
accepted configuration's actual forward intermediates.

Each stage uses Adam on changes scaled to the RMS size of its initial variables.
Logarithmic parameter scales are at least one so that a distance of exactly one
(`log(distance) = 0`) can still change.
Its objective is mean squared fitting error normalized by the desired output's
mean squared magnitude (with a numerical floor), plus `proximity_weight` times
the sum of mean squared normalized parameter changes. Proximity selects a nearby solution
among many possible fits. Complex fitting errors use squared absolute values.
For a zero target, fitting uses absolute mean squared error.

Positive distances and Coulomb entries are parameterized by exponentials.
There is **no minimum separation and no repulsion update**. Exact collisions and
nonfinite computations are rejected. Without `bounds`, initialization uses a unit
box and later coordinates are unrestricted. Zero-width bounds are allowed if
the remaining dimensions can separate the particles.

## Settings and diagnostics

All solver defaults are declared in `InverseSettings` in `inverse.py`:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `max_iterations` | 20 | Maximum reverse sweeps |
| `inner_steps` | 100 | Adam steps per reverse stage |
| `stage_steps` | `{}` | Per-stage overrides for `eigenvalues`, `dielectric`, `coulomb_response`, `distances`, `positions` |
| `learning_rate` | 0.01 | Adam learning rate for normalized changes |
| `delta_divisor` | 10 | Output step divisor, at least 1 |
| `proximity_weight` | 0.0001 | Preference for small intermediate changes |
| `spectrum_rmse_tolerance` | 0.00001 | Absolute spectrum RMSE required for convergence |
| `backtracking_steps` | 8 | Number of forward-verified coordinate candidates |
| `gradient_clip` | 10 | Maximum gradient norm per inner step |
| `save_intermediates` | `false` | Save each reverse stage's reconstructed tensors |

The output contains initial, target, and final spectra; initial and final
coordinates; per-stage errors and numerical termination reasons; coordinate
embedding errors; and each forward acceptance trial. Complex tensors are stored
as separate `real` and `imag` arrays. The final forward results also retain the
format consumed by `plots.ipynb`.

Statuses distinguish `converged`, `max_iterations`, `stalled`, and
`numerical_failure`. A low intermediate loss never establishes convergence.
Convergence is judged only by the complete forward spectrum's absolute RMSE on
the specified grid. No agreement between grid points is implied.

The first run of the included example reduced RMSE from approximately **0.642675
to 0.640834** after ten sweeps, without converging. It fit the replacement EELS
values well but made little progress reconciling the reconstructed responses
with a common geometry. This is evidence of the proposed method's limitation,
not a successful recovery of the target spectrum. Larger problems and repeated
eigenvalues can also make eigendecomposition gradients expensive or unstable.

Run numerical checks:

```bash
conda run -n torch python -m unittest -v test_inverse
```

Checks cover the original forward example, gradients against finite differences,
an actual reverse sweep, target isolation, coordinate bounds, rejection of invalid
candidates, convergence reporting, and singular or invalid inputs.
