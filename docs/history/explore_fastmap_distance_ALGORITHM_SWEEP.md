# Algorithm exploration with susceptibility distance

The preceding peak-objective pilot ranked susceptibility first by both mean
and median peak loss across seeds 42, 43 and 44. This experiment holds that
distance fixed at its original reference frequency (0.1) and explores the
FastMap/search/proposal settings. It changes neither the physics nor the peak
objective. Original spectrum MSE remains an analysis-only diagnostic.

## Registered design

`runs/algorithm_sweep.json` specifies twelve configurations. The exact prior
baseline is versioned in `runs/algorithm_sweep_base.json`.

| Configuration | Change from baseline |
|---|---|
| Baseline | Pool 32, 4 starts, dimension 3, k=8, 32 evaluations/round, refit embedding, all terminal elites, parent temperature 1, forced incumbent retention, local/relocation/restart=0.5/0.3/0.2 |
| Pool 64 | Pool size only |
| Starts 8 | Number of starts only |
| Embedding 8 | Embedding dimensions only |
| Neighbors 16 | k only |
| Reuse embedding | Project new pools into the initial embedding |
| More local moves | Proposal mixture 0.85/0.10/0.05 |
| More exploratory moves | Proposal mixture 0.30/0.40/0.30 |
| Selective elites | Terminal-elite ratio 0.25 (at most one of four terminals, with incumbent retention) |
| Colder parent selection | Temperature 0.1 |
| No forced incumbent retention | Disable the forced-incumbent policy; the best result remains globally recorded |
| Short rounds | 16 fresh objective evaluations per round |

Screening evaluates every configuration at **128 evaluations on seeds 42, 43,
44**: 36 runs. Complete seed blocks are ranked by **mean peak loss**, then median
peak loss, then variant ID as deterministic tie-breaks. The two best challengers
and the baseline proceed to confirmation, irrespective of the baseline's rank.

Confirmation uses **fresh seeds 45 and 46**, with **256 evaluations** for each
of those three configurations: six runs. Thus a complete sweep has 42 optimizer
runs and 6,144 fresh objective evaluations. This isolates configuration effects
from simply doubling the budget: the baseline receives the same confirmation
budget and seeds. Selection never inspects MSE. Fresh seeds reduce screening
selection bias, but two confirmation seeds and one target are still exploratory.

The best confirmation configuration by mean peak loss and the baseline are
verified at 48,001 frequencies. If the baseline wins, verify it and the best
challenger. The illustrated geometry for each is its best confirmation run;
the configuration ranking uses the full paired-seed mean, not that best seed.
Strict peak recall/precision and raw assigned frequency errors accompany the
scalar score. A low normalized loss alone does not establish precise peak
reconstruction.

The shared experiment wall-time cap is **7,200 seconds**. At the cap, active
children receive SIGINT and then SIGKILL after an eight-second cleanup allowance.
Partial records/checkpoints survive; incomplete blocks are not assigned invented
scores or selected as successful configurations.

## Parallelism and timing

Each seed block is assigned one available logical CPU from a distinct physical
core. Configurations for a given seed run serially in a deterministic randomized
order on that core. Different seed blocks run concurrently, normally three at
screening and two at confirmation. This pairs configurations with the same
seed/core rather than mixing SMT siblings. Coordinator work is placed on the
remaining cores when possible. Each child uses one Torch/BLAS thread.

Per-run metadata retains its recorded wall time and detailed objective,
signature and distance costs. `sweep.json` additionally records CPU affinity,
commands, timestamps and **whole-process** durations, including interpreter
startup. Use within-sweep timings for comparisons; historical sequential timings
and simultaneous runs have different resource conditions. Shared host resources
and thermal behavior can still affect elapsed time. Paired seeds also need not
produce identical trajectories when settings change RNG consumption or pools.

## Execute and inspect

```bash
MPLCONFIGDIR=/tmp/eels-algorithm-sweep-mpl conda run -n torch python -u \
  -m explore.fastmap_distance.algorithm_sweep \
  --config runs/algorithm_sweep.json --output outputs/algorithm_sweep_new
```

Output directories are new and never overwrite previous experiments. Artifacts:

- `config.json`, `base_config.json`, `configs/`: exact input plan and executable
  config for each screening/confirmation trial.
- `selection.json`: complete screening ranking and registered challenger decision.
- `sweep.json`, `heartbeat.json`, `events.jsonl`, `logs/`: process state, CPU mapping,
  timings, failures and live progress.
- `trials/<name>/`: config/resolved config, source/library provenance, peak and MSE
  records, peak lists/assignments, plots, timing samples and SQLite checkpoints.
- `run_summary.csv`, `aggregate.csv`, `REPORT.md`: every run and phase-separated
  statistics. Confirmation is reported separately from screening.
- `plots/`: convergence by evaluation/time, strict recall, analysis-only MSE,
  individual-run PDF and an index linking each trial's four-panel plot.
- `fine_*.json` / `fine_*.npz`: independent fine-grid spectra and both scores.

The existing recovery mechanism also supports these trial configs: use
`descriptor_suite --phase trial` with the archived trial config, a new output
directory/event log, and `--recover-from` the previous trial directory. Code,
config and library fingerprints must match. Restored computations retain both
peak and MSE records without recomputing spectra.

This sweep changes only experiment orchestration and reporting; the optimizer,
forward model, distance implementation and objective implementation are reused.
Tests validate every variant against the actual external configuration schema,
hold physics/objective/distance fixed, reject overlapping screening/confirmation
seeds, exclude incomplete seed blocks, and prove that MSE cannot select a
challenger. A small parallel end-to-end run checks the worker/plot/checkpoint path.
