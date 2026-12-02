# Shared configuration

Optimization inputs have `problem`, `solver`, `run`, and exactly one of
`target_positions`, `target_seed`, or `target_spectrum`. Positions have shape
`dimensions × electrons`. Supply a grid spacing for discrete searches; each site
holds at most one electron.

```json
{
  "problem": {
    "n_points": 10,
    "n_dimensions": 2,
    "bounds": [1, 1],
    "grid_spacing": 0.05,
    "frequency_range": [0.1, 5],
    "frequency_resolution": 1001,
    "spectrum_backend": "paired",
    "physical": {
      "q": 1, "electron_charge": 1, "epsilon_b": 2, "u0": 1,
      "gamma": 0.01, "fermi_level": 0,
      "boltzmann_constant": 0.00008617333262, "temperature": 300
    },
    "objective": {"type": "peaks"}
  },
  "target_seed": 123,
  "solver": {
    "type": "fastmap",
    "pool_size": 1024,
    "distance": {"type": "bare_transitions"},
    "embedding": {"dimensions": 8, "pivot_iterations": 10, "threshold": 0},
    "search": {"num_starts": 10, "round_evaluation_budget": 40},
    "sampling": {
      "local_probability": 0.4, "relocation_probability": 0.24,
      "restart_probability": 0.16, "half_swap_probability": 0.2
    }
  },
  "run": {
    "seeds": [42, 43, 44], "evaluation_budget": 1000,
    "threads": 1, "workers": 1, "wall_time_limit_seconds": 3600,
    "record_embeddings": true, "record_computation_events": true
  }
}
```

## Methods and accounting

- `fastmap`: mixed legal children and FastMap search. The candidate pool size is
  independent of the number of expensive objective evaluations.
- `random_search`: independent feasible draws, cached and counted by unique layout.
- `random_hops`, `gradient_hops`: warm-start FastMap, propose legal hops from the
  incumbent, and reserve FastMap exploration. These experimental methods require
  two dimensions and a grid. Use `run.warm_start_evaluations` and
  `solver.experimental` for `hops_per_batch`, `fastmap_exploration_per_batch`,
  `mode_temperature`, `proxy_mass_weight`, and `proxy_stages`. The prototype proxy
  retains its historical 0.1–30 frequency range; it does not replace true scoring.
  Gradient mode requires known target positions.
- `staged_reconstruction`: continuous coordinates, `objective.type="mse"`,
  `grid_spacing=null`, `run.iteration_budget`. Parameters live in `solver.settings`.
  This method has no wall-time setting; its iteration limit is retained explicitly.

To enable the retained decoder experiment, set `solver.mutation.type` to
`embedding_decoder`, choose `objective="anchor_distances"` or `"projection"`,
and set its `fraction`, gradient/repair budgets and trust radius. It requires
uniform `bare_transitions` distance. See `configs/embedding_decoder_pilot.json`.

## Distances

| `solver.distance.type` | Description | Extra controls |
| --- | --- | --- |
| `susceptibility` | Complex Frobenius distance at one frequency | `frequency` |
| `downsampled_spectrum` | Spectrum RMSE on a fixed frequency subset | `fraction` |
| `bare_transitions` | Normalized W1 between bare transition distributions | `weighting` |
| `casida` | Normalized W1 between RPA/Casida distributions | `weighting` |
| `compressed_casida` | Compressed transition-space RPA distribution | `weighting`, `bins` |
| `fsum` | Oscillator-strength distribution distance | `weighting` |
| `coulomb_eigenvalues` | Coulomb eigenvalue distribution distance | `weighting` |

Distance signatures guide search; the configured true objective selects candidates.
The `paired` spectrum backend retains all nonzero finite-temperature paired
transitions. It changes summation order, not the physical approximation.
`reference` retains the original formulation. The paired backend needs positive gamma.

## Mutations and search

`solver.sampling` controls local moves, relocation, independent restarts, and
centered half swaps within the same parent. Half swaps choose an axis and exchange
its two box halves. Invalid/overlapping layouts are rejected through the common
sampler. Probabilities must sum to one. Relocation count, attempts and repair
settings remain configurable in the same section.

`solver.search` retains `num_starts`, `round_evaluation_budget`, `embedding_mode`,
`pool_update`, `elite_count`, `temperature`, `method`, `k`, `neighbor_attempts`,
`max_neighbors`, `max_moves_per_start`, and `retain_global_best`. `elite_count`
may be an absolute count or a fraction, following the original FastMap engine.
The effective settings are saved with results.

`run.evaluation_budget` limits unique objective calls across the whole run, not
per round or start. Cached hits do not consume it. `run.fine_frequency_count`
adds a final analysis check when target positions are known. It never changes
which candidate wins.

## Sweeps and studies

Sweeps have `base` (a config object or path relative to the sweep config),
`variants` with `name` and recursive `overrides`, and optional `matrix` axes such as
`"solver.embedding.dimensions": [3,8,16]`. All cases call the ordinary runner.
Optional screening/confirmation stages use disjoint seeds and mean configured
objective to select challengers; analysis MSE cannot affect peak-loss selection.

Study configs have `{"study":{"type":"...", ...settings...}}`. File/dataset
references resolve relative to the config. See optimization inputs in `configs/` and study inputs in `study/configs/`.
Optimization settings migrated from `runs/` are indexed in `configs/MIGRATION.json`.
The old bespoke machine-specific scheduling is not replayed; migrated sweeps use
a deterministic variant/matrix order and configured workers.

Dataset and electron-count studies support `--resume` with their existing
`--output` directory. Inputs and source hashes must match; completed shards or
frequencies are loaded from cache. Other study types require a new output directory.
