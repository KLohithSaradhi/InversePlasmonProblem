# Run configurations

All versioned input configurations live here. A FastMap run archives an exact
copy of the selected file in its own `outputs/run_.../` directory.

| Config | Purpose |
| --- | --- |
| `fastmap_grid.json` | 10-electron grid optimization with explicit target coordinates |
| `fastmap_grid_100.json` | 100-electron grid optimization with a seeded random target |
| `fastmap_downsampled.json` | Current 10-electron setup with configurable sampled-spectrum RMSE distance |
| `fastmap_downsampled_smoke.json` | Same sampled distance with a 16-candidate pool and 16-evaluation budget |
| `fastmap_downsampled_retained_256.json` | 50%-spectrum distance, 256 candidates, 16 starts, all terminal elites, k=16, global-best retention; budget 10,000 |
| `fastmap_extended_susceptibility.json` | 0.1–30 with 6,001 frequencies; first-frequency susceptibility distance; retained-256 settings and budget 10,000 |
| `fastmap_extended_downsampled.json` | Same extended problem/settings; 50%-spectrum distance on 3,001 frequencies |
| `distance_dataset.json` | 1,000 grid configurations and forward intermediate matrices |
| `staged_reconstruction.json` | Existing continuous reconstruction experiment |
| `forward_uniform.json` | Existing random 100-point forward example |
| `forward_gaussians.json` | Existing explicit 100-point forward example |
| `forward_triangle.json` | Small forward regression example |

Run the FastMap experiment from the repository root:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json
```

Duplicate a file in this folder to define another experiment. FastMap inputs
have these sections:

- `problem.n_points`, `n_dimensions`, `bounds`, `grid_spacing`: particle count,
  dimension, bounding lengths from zero, and lattice spacing. Occupancy is at
  most one particle per intersection; no periodic wrapping is used.
- `problem.frequencies`, or `frequency_range` plus `frequency_resolution`: the
  complete sampled spectrum grid. An explicit vector takes precedence. The
  distance defaults to its first entry, not necessarily its smallest value.
- `problem.physical`: `q`, `electron_charge`, `epsilon_b`, `u0`, `gamma`,
  `fermi_level`, `boltzmann_constant`, `temperature`.
- Exactly one target field: `target_positions` (dimension-by-particle layout),
  `target_spectrum` (one value per frequency), or `target_seed` (random feasible
  target generated with the same problem parameters). `target_seed` permits
  changing particle count/dimension without writing a new target coordinate list.
- `torch_threads`: CPU thread count during the run.
- `solver.pool_size`, `run`, `embedding`, `search`, `sampling`: optimizer and
  discrete-proposal parameters.
- `solver.search.retain_global_best`: enabled in the FastMap examples. The
  shared hierarchical algorithm keeps the incumbent as a parent, active pool
  member, and first search start, alongside a separate new-child start. Requires
  at least two feasible pool candidates and two starts. Set to `false` for the
  previous policy. The adjacent/installed FastMapBBO must support this option.
- `solver.distance`: optional distance selection. Use
  `{"type": "downsampled_spectrum", "fraction": 0.1}` for raw FirstEELS RMSE on
  evenly spaced original frequency indices. The sample count is
  `max(1, ceil(fraction * M))`, including endpoints when at least two are selected.
  Fractions must be in (0, 1]; a single sample uses the first frequency.
  The objective always uses all original frequencies. The full downsampled
  config retains the current pool of 1,024 and budget of 10,000; the smoke config
  reduces these to 16 each.
- Omitting `solver.distance` uses susceptibility Frobenius distance. Explicitly
  select it with `{"type": "susceptibility", "frequency": 0.0}`; `frequency`
  defaults to the first configured entry. Legacy `solver.frequency` also works
  for this mode; specify the override in only one location.

The `run.seed` inside `solver` controls search/proposal randomness;
`target_seed` controls the separate synthetic target. The selected problem and
objective must remain fixed during a run. A `target_spectrum` should have been
generated with the intended frequency grid and physical parameters.

Output `config.json` is the original executable input. `resolved_config.json`
is an audit record of the realized problem and all effective settings, including
inherited defaults; it is not the input schema for a new run. To reproduce a
run, pass its archived `config.json` as input and use the recorded source/library
versions and dependency path.

Dataset and legacy commands accept their corresponding configs:

```bash
conda run -n torch python -m explore.fastmap_distance.generate runs/distance_dataset.json
conda run -n torch python forward.py runs/forward_triangle.json --output results_forward.json
conda run -n torch python inverse.py runs/staged_reconstruction.json --output results_inverse.json
```

Dataset storage continues under `explore/fastmap_distance/data/`, with its own
manifest and reproducible/resumable generation workflow. FastMap solver runs use
the new `outputs/` convention.
