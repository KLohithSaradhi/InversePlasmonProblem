# FastMap distances on grid configurations

This directory combines selectable response distances with a mixed discrete sampler
and an adapter to the external FastMapBBO hierarchical optimizer. Its local-search,
elite-selection, and FastMap embedding machinery is reused; Gaussian offspring
generation is replaced with occupancy-preserving proposals. Shared global-best
retention is implemented in the adjacent FastMapBBO repository.

## Run

From the repository root:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json
```

Every invocation creates a unique directory such as
`outputs/run_fastmap_grid_20261117_140000_ab12cd34/`. To choose a name or a
particular new directory:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json --name experiment_a
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json --output-dir outputs/run_experiment_a
```

Existing directories are never overwritten. Each directory contains:

```text
config.json             # Exact input snapshot, including problem parameters
resolved_config.json    # Actual problem and effective solver settings/defaults
metadata.json           # Status, timestamps, versions, source hashes, costs
run.log                 # Console output, per-evaluation loss, and exceptions
evaluations.jsonl       # Progress flushed as evaluations complete
loss_history.csv        # Raw and best-so-far loss, round, candidate ID
results.json            # Spectra, coordinates, full search diagnostics
summary.png             # Four-panel plot; optional with --no-plot
```

`metadata.json` distinguishes completion from convergence: a completed run may
have stopped at its budget. Failed/interrupted runs retain the input, log,
metadata, and any completed evaluation records. Source configs are never edited
by a run. Effective settings include inherited FastMap/search defaults, actual
pool size, distance settings, and sampling settings; unused Gaussian settings
are omitted. CLI dependency-path overrides are recorded in metadata.

The automatically generated `summary.png` has four panels:

- Actual candidate loss and best-so-far full-spectrum MSE at every fresh objective
  evaluation. Dotted boundaries labeled `r1`, `r2`, etc. mark hierarchical rounds.
  Cached score reuse and distance-signature computations do not add iterations.
- Final best spectrum versus the target spectrum.
- Target electron coordinates, when a synthetic target was supplied.
- Best-found electron coordinates on the same bounded grid.

The title shows the stopping reason. Reaching an evaluation budget does not
establish convergence. Coordinates are displayed as unlabeled sets, with no
forced particle matching or geometric alignment. Position panels support 1D,
2D, and 3D. A spectrum-only target has no known target coordinates, and its
panel says so.

Use `--no-plot` to defer plotting to the notebook. Plotting requires the optional
Matplotlib dependency. Open [plot_runs.ipynb](plot_runs.ipynb) and call
`plot_run("outputs/run_experiment_a")` to generate and display the same plots
using only that saved directory. To redraw from the CLI:

```bash
conda run -n torch python -m FastMapSolver.plotting outputs/run_experiment_a
```

New results retain `objective_loss_history`, `best_objective_history`, the
per-evaluation round/candidate metadata, and `target_positions`. Older results
may contain only best-so-far losses or omit target positions; these missing
values cannot be recovered from the old loss history alone.

Edit [runs/fastmap_grid.json](../runs/fastmap_grid.json) for the grid problem,
target, objective budget, FastMap/search settings, and sampler probabilities.
The example generates a synthetic target from `target_positions`. Alternatively,
use `target_spectrum` in the problem's frequency order or `target_seed` to sample
a feasible target with the configured particle count. Supply exactly one.
The [100-electron example](../runs/fastmap_grid_100.json) uses `target_seed`.
All target positions must satisfy the grid constraints. The **objective is full
spectrum MSE**. The embedding distance defaults to one susceptibility frequency;
the sampled-spectrum option below uses a configurable subset of frequencies.

The adapter imports an installed `fastmap_bbo`, or reads the adjacent
`../FastMapBBO` development checkout. To choose a checkout explicitly:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_grid.json --fastmap-source /path/to/FastMapBBO
```

Running a solver does not install or edit that repository. Its Python
dependencies must already be available. The adapter uses protected hierarchical
search hooks and should be retested when the external implementation changes.

The common solver interface is also supported:

```python
from solvers import get_solver

# problem is a PlasmonProblem with target_spectrum set.
result = get_solver("fastmap")(
    problem, pool_size=32,
    run={"seed": 42, "evaluation_budget": 40},
    search={"num_starts": 4, "round_evaluation_budget": 8, "embedding_mode": "refit"},
    sampling={"local_probability": 0.7, "relocation_probability": 0.2,
              "restart_probability": 0.1, "max_relocated_electrons": 3},
)
```

For manual evaluation, `create_optimizer(problem, ...)` exposes the external
ask/tell interface. The problem and objective must remain fixed during a run.

The output reports objective and signature evaluations separately, plus sampler
attempts, duplicate rejections, operators, parent IDs, round histories, timings,
and final forward verification. Generating a synthetic target and verifying the
final spectrum each add one forward call outside the search objective budget.
Embedding all candidates can require more signature evaluations than the number
of objective evaluations. Gaussian `initial_sigma`, `sigma_scale`, and
`sigma_decay` settings are rejected rather than silently ignored.

## Distance

The scalar objective is selectable independently of embedding distance. Set
`problem.objective` to `{"type": "peaks"}` for one-to-one peak matching with
missing/extra peak penalties. Full-spectrum MSE is then logged for analysis and
has zero optimization weight. See the [peak-objective guide](../explore/fastmap_distance/PEAK_OBJECTIVE.md)
and [executed rerun](../explore/fastmap_distance/PEAK_RESULTS.md). Omitting this
setting preserves legacy MSE runs.

Frequency-distribution descriptors are also available through `solver.distance`:
`{"type": "casida"}`, `{"type": "compressed_casida", "bins": 3}`,
`{"type": "fsum"}`, `{"type": "bare_transitions"}`, and
`{"type": "coulomb_eigenvalues"}`. They use normalized 1D Wasserstein
distance and the actual forward-model occupations. See the
[descriptor experiment guide](../explore/fastmap_distance/DESCRIPTORS.md)
for assumptions, numerical-failure handling, timing logs, and the approved pilot.

Choose a distance with `solver.distance`. Omitting this field preserves the
original susceptibility distance. Both modes cache signatures by canonical
occupied-site IDs and report signature costs separately from objective costs.

### Downsampled spectrum

Use [runs/fastmap_downsampled.json](../runs/fastmap_downsampled.json):

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_downsampled.json
```

Its `solver` section includes:

```json
"distance": {"type": "downsampled_spectrum", "fraction": 0.1}
```

For M original frequencies, select `k = max(1, ceil(fraction * M))` indices
uniformly from 0 through M-1, rounding to the nearest integer (ties to even).
Include both endpoints when k is at least two; k=1 uses the first entry.
`fraction` must be in (0, 1]. For M=100 and fraction=0.1, the indices are
`[0, 11, 22, 33, 44, 55, 66, 77, 88, 99]`. Selection uses the original frequency
order and the same subset for every candidate throughout a run.

The distance is RMSE between the two raw FirstEELS vectors:

```text
d(A, B) = sqrt(mean_j (FirstEELS_A(omega_j) - FirstEELS_B(omega_j))^2)
```

Amplitudes are not normalized. Each new signature computes only the selected
frequencies, sharing one Hamiltonian eigensystem across them, and caches the
resulting k-value vector. The objective still evaluates MSE on **all M original
frequencies**; the mixed sampler and hierarchical search are unchanged. A later
full objective evaluation recomputes its forward pass; it does not currently
reuse the signature's intermediate matrices. Reducing frequency count therefore
does not imply a proportional reduction in total runtime.

The full example retains the current 1,024-candidate pool and 10,000-evaluation
budget. For a short validation run with 16 candidates and 16 objective evaluations:

```bash
conda run -n torch python -m FastMapSolver runs/fastmap_downsampled_smoke.json
```

Resolved settings, metadata, and logs record the selected indices/frequencies,
fraction, signature time, and completed sampled-frequency count. Use the same
plotting notebook for either mode. Sparse samples can miss narrow spectral peaks;
the full-spectrum objective remains the measure of the final fit.

### First-frequency susceptibility

Select `"distance": {"type": "susceptibility"}` or omit `solver.distance`.
For configurations A and B, use the complex Frobenius norm:

```text
d(A, B) = sqrt(sum_ab |chi_A(omega_ref)[a,b] - chi_B(omega_ref)[a,b]|^2)
```

Both real and imaginary parts contribute. The norm is not squared. By default,
`omega_ref` is the **first configured frequency**, which is 0.1 in the current
experiment. Passing `frequency=0.0` explicitly requests a static response. The
model's usual undefined-denominator checks still apply, including when gamma is
zero.

Each signature computes the Hamiltonian eigensystem and just one susceptibility
matrix using the shared forward equations. It does not compute a full spectrum,
dielectric eigenvalues, or EELS. Signatures are cached by the sorted occupied-site
IDs, so particle relabeling does not trigger another calculation. Cache counters,
failed attempts, and signature wall time are exposed separately from the
objective-evaluation budget.

```python
import json
from pathlib import Path
from problems.plasmon.problem import PlasmonProblem
from FastMapSolver import SusceptibilityDistance

config = json.loads(Path("runs/distance_dataset.json").read_text())
problem = PlasmonProblem.from_config(config["problem"])
metric = SusceptibilityDistance(problem)  # or frequency=0.0
a, b = problem.sample(42), problem.sample(43)
print(metric(a, b))
print(metric.diagnostics())

# With the external FastMapBBO Optimizer, pass these callbacks:
# embedding_fn=metric.signature
# distance_fn=metric.between_signatures
```

The ordering of each response matrix is the ordering of occupied site IDs in
C-order over the grid. Reordering input particles gives the same signature.
Different configurations' rows are aligned by sorted-site **rank**, not by a
common physical location. A small move can change that ordering abruptly. The
distance is not rotation/translation invariant and is not guaranteed to separate
all configurations or track full-spectrum loss. It is a pseudometric on geometry
through the single-frequency signature. These limitations should be tested before
interpreting FastMap neighborhoods as physically local.

## Mixed discrete sampling

Encode a configuration as an unordered set of N occupied site IDs, with a
canonical sorted tuple used for equality and caching. The current unit-square
grid has 441 sites. Initial configurations choose N distinct sites uniformly.

Generate children by occupancy-preserving moves:

1. **Local hop:** move one electron to an adjacent empty intersection, respecting
   box boundaries and no wrapping. This supplies small geometric changes.
2. **Relocation:** exchange occupied and empty sites over longer distances;
   occasionally move several electrons to change configurations more substantially.
3. **Fresh sample:** reserve some children for independent uniform configurations
   to reduce dependence on the first population and its elites.
4. **Central half swap (optional):** choose one axis uniformly and exchange the
   two spatial halves of the same parent, keeping the order within each half.
   In 2D this exchanges left/right or bottom/top blocks; it does not reflect
   either block. A central grid row/column stays fixed when the axis has an odd
   number of sites. Thus the current 21-site axis maps indices 0–9 to 11–20
   and vice versa, leaving index 10 fixed (for example x=0.10 becomes 0.65).
   This discrete convention is a collision-free, reversible permutation.

The default proposal probabilities are **70% local**, **20% relocation**, and
**10% restart**. Relocations uniformly choose between one and
`max_relocated_electrons` occupied sites (default 3, capped by available sites)
and replace them with the same number of currently empty sites. Global
relocations may happen to land nearby. Local hops are selected uniformly among
legal axial occupied-to-empty edges; diagonal moves and periodic wrapping are
not used. These are heuristic optimization proposals, not a physical equilibrium
sampler or tuned optimal settings.

Set `sampling.half_swap_probability` to enable central half swaps (default 0).
All four probabilities must sum to one. For example, to allocate 20% to swaps
while retaining a 5:3:2 ratio among the other moves:

```json
"sampling": {
  "local_probability": 0.4,
  "relocation_probability": 0.24,
  "restart_probability": 0.16,
  "half_swap_probability": 0.2,
  "max_relocated_electrons": 3,
  "attempts_per_child": 100
}
```

Only axes with a grid-aligned upper bound and at least two sites are eligible,
so both blocks lie symmetrically about the physical box centre. Enabling swaps
without an eligible axis raises an error. Each parent supplies at most one
direct swap child per eligible axis; unchanged layouts and previously generated
children are rejected by the usual global deduplication. Accepted swaps log
their parent and `half_swap_axis_0`, `half_swap_axis_1`, etc., in the ordinary
sampling diagnostics. Disabling swaps preserves the original seeded sampler.

`MixedGridSampler` excludes all previously generated canonical occupancies before
paying for susceptibility or spectrum calculations. This includes relabelings
and candidates from older pools. Proposal probabilities are not guaranteed
offspring fractions: rejecting duplicates changes the accepted mix, which is
logged. Parent selection retains the external elite probability rule; restarts
have no parent.

Sampling is bounded by `attempts_per_child * requested_children` attempts.
`sampling_attempt_limit` is distinct from `grid_space_exhausted`: failing to
produce more unseen neighbors does not establish an optimum. Partial batches
fill the pool with existing candidate IDs and cached scores, and a new child is
always included among the starts. When no new candidates can be generated,
remaining unevaluated archived candidates are scored before stopping, unless
the objective budget runs out. At complete occupancy there is one unlabeled
configuration, evaluated once. Tiny initial spaces shrink the initial pool.

Caching objective values must remain enabled. Neither a new configuration nor
an objective evaluation is created for an old occupancy under a new label.

An experimental alternative generates targets in the fitted FastMap space and
decodes them with position gradients. Enable it alongside uniform
`"distance": {"type": "bare_transitions"}` by adding to `solver`:

```json
"mutation": {"type": "embedding_decoder", "objective": "projection"}
```

`objective: "anchor_distances"` selects the FMED paper's reference-distance
objective instead. Both modes use descriptor calculations during decoding, then
assign distinct grid sites and repair legal moves. The full spectrum is used
only by the outer objective. This prototype requires SciPy (included in the
`peaks` extra), supports at most 30 electrons, and remains opt-in. See the
[decoder design and pilot](../explore/fastmap_distance/EMBEDDING_DECODER.md).

## Global best retention

The run configs enable `solver.search.retain_global_best: true`. This option
belongs to the shared FastMapBBO hierarchical algorithm; the grid adapter uses
its elite-selection and retention policy while supplying discrete offspring.
It requires the updated adjacent FastMapBBO checkout (or an installed version
containing that option).

After a best candidate has been observed, each new round includes it in the
parent elite set, retains its existing ID in the active pool, and uses it as
the first search start. It occupies an existing elite slot rather than expanding
the elite count. Parent eligibility does not guarantee a sampled child: the
existing temperature-based probabilities still apply.

A separate start is guaranteed to be a new child. Consequently, enabling the
option requires at least two feasible configurations in the pool and at least
two starts. Both starts use the existing quotas; no pool slots, starts, or
objective budget are added. Cached incumbent scores do not consume new objective
evaluations. The policy applies to both `retain_elites` and `replace_all`; in
the latter case the incumbent still reserves one pool slot. Set the flag to
`false` to reproduce the previous policy; it defaults to `false` in FastMapBBO.

Round histories record `global_best_index_at_start` and its objective, alongside
the best known ID/objective at the time of each record. They can be checked
against `start_indices`, `pool_indices`, and `elite_indices`. Retention is an
experimental search policy, not evidence that the final fit improves.

## Recoverable extended-frequency runs

For multi-hour runs, the dedicated worker adds `checkpoint.sqlite3` and a live
`heartbeat.json` inside the output directory. Each completed objective value
and distance signature is committed to disk. It also verifies the final fit on
48,001 frequencies over 0.1–30 and saves `frequency_validation.*`.

```bash
conda run -n torch python -m FastMapSolver.worker runs/fastmap_extended_susceptibility.json --output-dir outputs/run_extended_new
```

After interruption, use the archived config, a **new** output directory, and
the old output directory as `--recover-from`:

```bash
conda run -n torch python -m FastMapSolver.worker outputs/run_extended_new/config.json --output-dir outputs/run_extended_recovered --recover-from outputs/run_extended_new
```

Recovery rebuilds the deterministic search from its seed and reuses completed
forward computations, including signatures. Config, code, and library
fingerprints must match. Search budgets include replayed evaluations; fresh
computation and restored-cache counts are reported separately in the heartbeat
and final metadata. This is a dedicated single-optimizer process; its cache
hooks do not change the ordinary CLI. The earlier interrupted runs did not
have this cache and cannot use `--recover-from`.

A simple occupied-to-empty global replacement is a useful first baseline. It is
less local geometrically, but always preserves N, bounds, and exclusion. Rounding
Gaussian coordinate proposals would require resolving collisions and duplicate
configurations, and would make the sampling distribution harder to reason about.

Tests cover feasible/reproducible proposals, nonwrapping local moves, bounded
relocations, restarts, global deduplication, finite-space termination, archive
draining, both embedding modes, and compatibility with the shared solver API:

```bash
conda run -n torch python -m unittest discover -v
```
