# Gradient-ranked grid moves: registered pilot

The user authorized a comparison of ordinary FastMap and gradient-ranked legal
moves on 10 and 20 electrons. A random-hop control is included to distinguish
the value of gradient ranking from the value of adding local hops. The paused
100-electron runs remain stopped.

## Protocol

- Three methods × two particle counts × seeds 42,43,44: **18 trials**.
- Every trial has **180 seconds of search wall time** on one physical CPU with
  one Torch/BLAS thread. Configurations sharing a seed use the same physical
  CPU, run serially, and have a randomized method/size order. Three seed blocks
  run concurrently. The trial batch should take roughly 18–19 minutes.
- The true evaluator uses the paired-response backend, 6,001 frequencies over
  0.1–30, gamma=0.01, the existing peak-assignment objective, and the same unit
  box and 0.05 grid. MSE remains analysis-only. Target generation is common
  preparation outside the search budgets and is timed separately.
- The ten-electron target is the preceding fixed target. The twenty-electron
  target is sampled once with seed123. Every method/seed uses that same target
  for a given N. This is one target per size, not a multi-target benchmark.

Ordinary FastMap uses susceptibility distance at 0.1, pool32, four starts,
embedding dimension3, k8, refit embedding, 16 evaluations per round, incumbent
retention, and the original proposal mixture 0.5/0.3/0.2. Its evaluation ceiling
is deliberately inactive: the external wall-time deadline controls the trial.

The hybrid methods first consume the **same four FastMap observations**. They
then repeat three unseen legal local hops followed by one FastMap request.
The random arm shuffles eligible hops; the gradient arm ranks them using the
first-order proxy change. Every tested hop preserves electron count, distinct
occupied sites, bounds and grid occupancy. All true observations are cached
and shared between that trial's two proposal streams. The FastMap exploration
stream maintains its own ask/tell state; the local gradient uses the best
incumbent found by either stream.

## Gradient proxy

For q=1, the Coulomb matrix follows directly from H. The derivative therefore
includes both Hamiltonian and Coulomb effects. With fixed particle labels, one
electron hop changes one H row/column. The method computes its **exact finite
matrix change** and predicts the proxy change as `<dL/dH, delta_H>`.

The proxy uses all finite-temperature transitions and batched dielectric
eigenvalues with an autograd-preserving path. A soft weighted maximum over EELS
modes uses temperature0.02. Its loss is the mean squared difference of
normalized spectral CDFs plus 0.1 times the squared log ratio of total intensity.
The total-intensity term retains scale rather than allowing normalization to
hide response collapse.

- First 60% of the budget: gamma0.1, 601 frequencies.
- Last 40%: gamma0.05, 1,201 frequencies.

Broadened target preparation, gradient forward/backward work, matrix-change
ranking, logging, and signature/FastMap work consume the search budget. A
sensitivity is reused only while the incumbent and proxy stage are unchanged.
The full gradient matrix, proxy spectrum/target, site IDs and stage are saved
on each new gradient call. Proxy values **never select incumbents**: all
acceptance uses true peak loss. Numerical gradient failures are logged and
fall back to shuffled legal hops, rather than silently using nonfinite scores.

## Timing and reporting

A full evaluation contributes to the primary result only when its spectrum and
score complete by the wall-time deadline. An in-flight evaluation finishing
later is retained in the logs/SQLite database with `within_budget=false` and
cannot improve the reported incumbent. Process overrun is reported. All
methods independently verify their selected incumbent after the search budget;
this verification is separately timed and cannot change the selection.

Primary reporting metric: strict peak recall within0.02 at the **peak-loss-selected**
incumbent. Also report precision, peak loss, analysis MSE, number of budgeted
full evaluations, gradient costs/failures, and overrun. A lower peak loss alone
does not establish better precise peak matching. Pairwise comparisons use
matched seeds against both controls. Three seeds give exploratory evidence,
not a general method ranking or significance claim.

## Validation and artifacts

The preflight checks the differentiable spectrum against the original forward
model, a central finite-difference directional derivative, and exact finite
rank-two hop predictions. A nine-run small end-to-end smoke verified shared
warm-start observations, full-score verification, deadline accounting, and
finite gradients. The full repository test suite passed99 tests.

[Input plan](../../runs/gradient_pilot.json).
The frozen runtime, sources/libraries, case inputs, per-frequency spectra,
SQLite full-evaluation records, peak/MSE traces, proxy-gradient arrays, proposal
rankings, commands/CPU assignments, and stage/gradient timings are archived in
`outputs/gradient_pilot_20261128/` and its adjacent `_runtime/` directory.
Reports include paired CSVs, time curves for true loss/recall/MSE, and a PDF
containing every trial.

To stop the pilot, create `outputs/gradient_pilot_20261128/STOP`. This does not
resume or alter any paused 100-electron experiment.
