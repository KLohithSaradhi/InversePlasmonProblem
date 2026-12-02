# Run configurations

All versioned input configurations live here. A FastMap run archives an exact
copy of the selected file in its own `outputs/run_.../` directory.

| Config | Purpose |
| --- | --- |
| `descriptor_suite.json` | Approved eight-distance, three-seed pilot with offline analysis and two-hour cap |
| `descriptor_suite_peaks.json` | Same 24 trials optimizing peak assignment; original MSE logged only for analysis |
| `algorithm_sweep.json` | Susceptibility distance: 12 algorithm configurations, screening and fresh-seed confirmation |
| `algorithm_sweep_base.json` | Exact fixed baseline, physical problem and peak objective for the algorithm sweep |
| `algorithm_sweep_100.json` | Same 42-run algorithm sweep at 100 electrons; long, resumable execution |
| `algorithm_sweep_100_base.json` | Fixed 100-electron target and unchanged peak/physics/search settings |
| `algorithm_100_best.json` | One 100-electron trial using the saved 10-electron winner: susceptibility, 16 evaluations/round, budget 256 |
| `algorithm_100_best_plan.json` | Resumable single-run launcher, live ETA, and fine verification |
| `algorithm_100_best_paired.json` | Same best-settings 100-electron trial with the paired-response spectrum backend |
| `algorithm_100_best_paired_plan.json` | Paused paired-backend single-run launcher and live ETA |
| `electron_count_visualisation.json` | Nested layouts and forward spectra for 10–1,000 electrons; 1,000-electron spectrum off by default |
| `single_electron_displacements.json` | Explore notebook Study 2: 10-electron seed-42 baseline plus 12 single-electron shifts; 0.1–30 at 6,001 frequencies, saved spectra and timings |
| `fastmap_best_freq5.json` | Best observed 10-electron final peak-match setup: bare-transition W1, 8D, seed 43, pool 32, four starts, round16; spectrum/objective limited to 0.1–5 at 1,001 frequencies |
| `fastmap_best_freq5_plan.json` | Fixed 1,000-evaluation run of the capped-frequency setup, with a same-band 4,001-frequency post-run check |
| `gradient_pilot.json` | Equal-wall-time FastMap, random-hop and gradient-ranked-hop pilot: 10/20 electrons, three paired seeds |
| `fastmap_dimensions.json` | Susceptibility-distance elbow study: nested FastMap dimensions, held-out samples and mutation pools |
| `embedding_dimension_comparison.json` | Controlled optimization at 3/8/12/16 dimensions, fixed mutation, matched 10/20-electron targets and seeds, equal wall time |
| `distance_dimension_comparison.json` | Fresh 48-trial susceptibility versus bare-transition comparison across 3/8/12/16 dimensions, fixed mutation and wall budgets |
| `bare_transitions_d16_1000.json` | Bare-transition W1, 16D, seed 43: 1,000 evaluations each at 10/20 electrons; four starts, 16 evaluations/round |
| `bare_transitions_d16_starts8_round64_1000.json` | Same distance, dimensions, targets and total budgets; eight starts, 64 evaluations/round, pool 64, all distinct terminal elites retained |
| `embedding_decoder_pilot.json` | Three-seed 10/20-electron pilot: mixed mutation, FMED anchor-distance gradient decoder, and direct FastMap-projection gradient decoder; 128 true evaluations each |
| `descriptor_suite_full.json` | Subsequent multi-target comparison, prepared but not launched by the pilot |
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

`fastmap_freq5_starts10.json` sets the 10-electron, bare-transition W1, 8D
experiment to 10 starts and 40 evaluations per round (four per start), with
pool size 32 and the 0.1–5 frequency band. `fastmap_freq5_starts10_plan.json`
repeats it for seeds 42, 43 and 44, each capped at 1,000 unique evaluations.
Use `explore.fastmap_distance.long_algorithm_sweep.freeze_runtime` to freeze
the plan and sources, then run `python -m explore.fastmap_distance.band_limited_suite
--plan /absolute/runtime/input_plan.json --output /absolute/new/output` from
that runtime. The suite writes per-seed spectra, settings, evaluation logs,
timings and plots, plus a comparison against objective evaluations.

`fastmap_freq5_starts10_halfswap.json` adds central same-parent half swaps at
20% proposal probability; local/relocation/restart probabilities become
40%/24%/16%. Its companion `fastmap_freq5_starts10_halfswap_plan.json` retains
the same three seeds, 1,000 evaluations per seed, 10 starts and 40 evaluations
per round. This is a separate variant; prior run configs and outputs are kept.

`fastmap_freq5_starts10_halfswap_pool1024.json` increases the half-swap variant
to 1,024 active candidates. Its companion `_plan.json` retains seeds 42–44,
10 starts, 40 evaluations per round and 1,000 evaluations per seed. FastMap
embeds the full pool; local searches score a subset of it before the next
generation, so the pool can be larger than the total objective budget.

The `fastmap_freq5_starts4_halfswap_pool4096` and
`fastmap_freq5_starts10_halfswap_pool4096` configs and companion plans compare
4 and 10 starts with 4,096 candidates. Round budgets are 16 and 40 respectively,
preserving four evaluations per start. Each arm runs seeds 42–44 for 1,000
unique evaluations per seed, with a one-hour safety deadline per run.

`fastmap_freq5_starts10_halfswap_pool4096_2000.json` and its companion plan
repeat the ten-start setup for 2,000 unique evaluations per seed (42–44).
The pool stays 4,096 and the round budget stays 40. The first 1,000 queries
are compared with the preceding ten-start, 1,000-evaluation experiment.
