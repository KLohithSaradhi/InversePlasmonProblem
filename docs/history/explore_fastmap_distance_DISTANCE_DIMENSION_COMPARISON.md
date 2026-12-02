# Bare-transition versus susceptibility distance: controlled comparison

The user approved a fresh comparison after the older descriptor benchmark showed
higher mean strict peak recall for bare transitions despite a worse median scalar
peak loss. Both distances are rerun together under the current evaluation backend
and the same wall-time budgets; previous susceptibility runs are retained but are
not substituted for fresh controls.

## Registered experiment

- Distances: complex susceptibility Frobenius norm at frequency 0.1, and
  Wasserstein-1 between the uniform unit-mass distributions of bare transition
  energies. Actual finite-temperature Fermi occupations define eligible
  transitions, as in the prior implementation. No descriptor weighting is tuned.
- Dimensions: 3, 8, 12 and 16; electron counts: 10 and 20; seeds: 42,43,44.
  **48 trials**, each with **180 seconds of search wall time**.
- Three matched-seed blocks run concurrently on separate physical cores, with
  one Torch/BLAS thread per process. All 16 configurations in each seed block
  run serially on the same core in randomized order. Expected search wall time
  is about 49–50 minutes, followed by plots and an artifact audit.
- Each N/seed shares the identical initial 32-candidate pool across all eight
  distance/dimension combinations. Initial pivot prefixes are matched across
  dimensions within each distance; the two distances can select different pivots.
  Subsequent search trajectories are allowed to diverge.
- Only distance kind and dimension count vary. Mutation stays 50% local,
  30% relocation and 20% restart, with unchanged legality, duplicate handling
  and relocation limit. Ordinary FastMap retains pool32, four starts, refit
  embedding, ten pivot iterations, zero threshold, k-neighbors8, global-best
  retention and 16 evaluations per round. No external gradient-hop arm is used.
- Targets are exact copies of the preceding 10/20-electron pilot cases and are
  independently verified once before search. Every true score uses the paired
  backend, gamma0.01 and6,001 frequencies over0.1–30 on the same0.05 spatial grid.
  The existing true peak loss alone selects incumbents; MSE is analysis-only.

## Timing, reporting and diagnostics

Initialization, signatures, distance/embedding work, mutation, full forward and
peak scoring, and ordinary logging consume the search budget. Full scores
finishing after the deadline are archived and excluded from selection. Every
selected incumbent is independently verified after search, with that verification
and diagnostic serialization timed outside the budget.

The study also saves the actual fitted coordinates and occupied sites for each
visited pool. Their serialization is inside the search budget. This is observation
of the existing embedding; it does not alter pivot selection, proposed mutations,
random streams or objective values. Per-round active coordinate counts are logged.
No Euclidean squared-distance-energy interpretation is assumed for Wasserstein-1;
normalized distance stress and nearest-neighbor preservation can be assessed from
these saved embeddings instead.

Primary reporting is strict peak recall within0.02 at the peak-loss-selected
incumbent. Also report precision, peak loss, passive MSE, evaluation counts,
signature and raw distance-call costs, and search rounds. Best encountered recall
is a retrospective diagnostic and cannot select the reported result. Paired CSVs
compare bare minus susceptibility at each dimension, and higher dimensions minus
three dimensions within each distance. One target per electron count and three
seeds provide exploratory evidence, rather than a general method ranking.

All configurations, candidate pools, per-evaluation spectra in SQLite, full peak
lists/assignments, JSONL scores/timings, final layouts/spectra, per-round embeddings,
algorithm/mutation diagnostics, raw logs, independent verification and frozen
source/library provenance are retained. Reports plot every run and include a
48-page PDF, paired curves, summary plots and scalar CSVs.

[Input plan](../../runs/distance_dimension_comparison.json) ·
[Runner](dimension_optimization.py) · [Report generator](distance_dimension_report.py).

Registered output: `outputs/distance_dimension_comparison_20261128/`, plus its
adjacent `_runtime/` frozen source directory. A `STOP` file in the output directory
requests an orderly stop. The paused 100-electron runs remain stopped.
