# Controlled optimization test of FastMap dimensions

The user approved an optimization comparison at 3, 8, 12 and 16 dimensions
following the distance-preservation elbow study. This experiment tests whether
higher fidelity to the current distance actually improves the search.

## Registered design

- Four dimension counts × 10/20 electrons × seeds 42,43,44: **24 fresh trials**.
- Every trial receives **180 seconds of search wall time**. Three seed blocks
  run concurrently on separate physical cores with one Torch/BLAS thread each.
  All eight configurations in a seed block run serially on the same core, in
  randomized order. Expected compute wall time is about 24–25 minutes, followed
  by plotting and an artifact audit.
- The only algorithm configuration change across arms is
  `solver.embedding.dimensions`. Initial 32-candidate pools are identical for
  each N/seed across all four arms. First three embedding coordinates also
  share the same initial pivot path. Evaluated starts and later proposals may
  differ, as intended. The random generator streams are initialized with matched
  seeds, rather than forcing the same realized trajectory after divergence.
- Ordinary FastMap uses susceptibility Frobenius distance at frequency 0.1,
  pool size 32, four starts, k-neighbors 8, refit embedding, ten pivot iterations,
  zero embedding threshold, global incumbent retention, and 16 true evaluations
  per round. Mutation mechanics and the 50% local / 30% relocation / 20% restart
  mixture are unchanged, including legality checks, duplicate rejection and a
  maximum of three relocated electrons. No external gradient/local-hop stream
  is included.
- Targets are exact copies of the preceding pilot's 10/20-electron cases.
  Their archived spectra are independently recomputed once before search;
  target checks and copy/hashes are logged separately from search budgets.
- Every true evaluation uses the paired backend, 6,001 frequencies over 0.1–30,
  gamma 0.01, the same physical constants, bounds and 0.05 grid, and the unchanged
  peak-assignment loss. Only true peak loss selects the incumbent. The original
  full-spectrum MSE stays analysis-only.

## Timing and analysis

Initialization, initial-pool logging, distance signatures, FastMap embedding,
mutation, true forward/scoring work and ordinary logging consume search time.
A full score is eligible only if its spectrum and scoring finish by the deadline.
An in-flight score completing later is logged and cannot update the reported
incumbent. Independent final verification occurs after the deadline for every
arm and is timed separately. Algorithm-diagnostic serialization and final plots
are postprocessing outside the search budgets.

The primary report is strict peak recall within 0.02 at the **peak-loss-selected**
incumbent. Also report peak precision, true peak loss, passive MSE, true evaluation
counts, signature cost, completed rounds and total wall time. Best encountered
recall is retained as a retrospective diagnostic; it never selects a result.
Paired comparisons use each fresh three-dimensional trial as baseline. Earlier
pilot baselines are not substituted. One target per size and three seeds support
exploratory conclusions, rather than a general ranking or a significance claim.

The frozen runtime protects the running comparison from later edits. Trial
artifacts include exact configs and initial pools, complete full spectra in
SQLite, JSONL scores/peaks/MSE/timings, selected layouts/spectra, final verification,
algorithm round and mutation diagnostics, and source/library provenance. Reports
contain paired CSVs, all-run time curves, per-trial plots and a 24-page PDF.

[Input plan](../../runs/embedding_dimension_comparison.json) ·
[Runner](dimension_optimization.py) · [Report generator](dimension_optimization_report.py).

Registered output: `outputs/embedding_dimension_comparison_20261128/`, with its
adjacent `_runtime/` directory. Creating `STOP` in that output directory requests
an orderly stop. No 100-electron run is resumed by this experiment.
