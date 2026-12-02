# RPA descriptor distance experiments

The descriptor study implements the experiment approved on November 26, 2026,
based on *Descriptors for FastPivot inverse design of EELS*. It plugs
frequency distributions into the existing discrete FastMap optimizer. The
objective remains the existing full FirstEELS spectrum MSE.

## Distances

Choose one through `solver.distance`:

```json
{"type": "casida"}
{"type": "compressed_casida", "bins": 3}
{"type": "fsum"}
{"type": "bare_transitions"}
{"type": "coulomb_eigenvalues"}
```

These use one-dimensional Wasserstein distance between distributions with unit
total mass. Each mode initially has equal mass, so differing numbers of modes
can be compared without particle/transition correspondence. Equal distributions
can arise from different geometries: this is a pseudometric on configurations.
Coulomb eigenvalues remain signed matrix features, not claimed frequencies.

`"weighting": "charge_norm"` is an optional ablation for the four response
descriptors. It uses squared norms of the induced mode-charge vectors (and B
columns for bare transitions). This is a nonnegative oscillator-strength proxy,
not an exact EELS intensity. The Coulomb baseline supports uniform weights only.

The code uses the forward model's actual Fermi occupations, including temperature
and Fermi level, instead of imposing the PDF's half-filling assumption. For each
pair with `E_j > E_i` and `f_i > f_j`, define

```text
Delta_t = E_j - E_i
B[:,t] = psi_i * psi_j * sqrt(Delta_t * (f_i-f_j))
chi(z) = 4 B (z^2 - D^2)^-1 B.T, z=omega+i*gamma
M = D^2 + 4 B.T V B
L = B B.T
```

Casida frequencies are `sqrt(eig(M))`; f-sum frequencies are the positive modes
of `4 sqrt(L) V sqrt(L)`. **The PDF's bond formula has a sign error for the
repository's hopping convention:** `L_ab = H_ab rho_ab` off diagonal and
`L_aa = -sum_{b != a} L_ab`. The transition identity, bond identity, charge
conservation, and complex-frequency determinant identity are independently tested.

Compression groups transition energies into fixed linear bins per geometry. For
each bin, factor `A_k = sum B_t B_t.T` by SVD, retaining singular values above
`1e-12` of the largest. Assign its factors a single frequency, the B-norm-weighted
RMS transition energy. This preserves the leading f-sum moment up to the logged
rank tolerance. Three bins and six bins are compared offline.

Squared frequencies below `-1e-10 * max(1, max(abs(eigenvalues)))` are reported as
unstable and raise an error. Only negative values within that explicit roundoff
tolerance are treated as zero; the uniform f-sum zero mode is removed. A genuinely
zero-response system has an explicitly diagnosed unit atom at zero. An
indefinite V is logged and does not by itself prove M is unstable.

## Approved pilot

```bash
MPLCONFIGDIR=/tmp/eels-matplotlib conda run -n torch python -u \
  -m explore.fastmap_distance.descriptor_suite runs/descriptor_suite.json
```

The command creates a unique `outputs/descriptor_suite_<timestamp>_<id>/`:

1. Audit checksums for the existing 1,000-configuration dataset and check three
   archived spectra against the current model. Use a deterministic 80/20
   configuration split. Save signatures for all eight methods and the weighted
   Casida/six-bin compression ablations.
2. Compare against stored-spectrum RMSE on 20,000 development pairs and all
   held-out pairs. Save Pearson/Spearman correlations, 100 configuration-level
   bootstrap samples, neighbor recall at 10, common-valid comparisons, and
   Coulomb-definiteness strata. Resample configurations before forming bootstrap
   pairs; do not assume pair observations are independent.
3. Validate 50 fixed held-out configurations at 6,001 frequencies over 0.1–30.
   Report the PDF's directed top-four peak error and a padded symmetric assignment
   score: unmatched peaks cost the full frequency span. All errors are divided by
   that span. Predictions are restricted to the evaluated band. Strong observed
   peaks use 5% maximum-spectrum prominence and the four largest prominences;
   endpoint peaks cannot be detected by this local-maximum rule.
4. Run eight methods at seeds 42, 43, 44, with pool 32, four starts, k=8, and 128
   fresh objective evaluations per trial. Reuse the current extended-frequency
   target, 6,001-frequency objective, sampler, and search policy. Randomize method
   order within each seed and record the schedule. Compare loss versus evaluations
   and wall time. Verify the best runs from the two best-performing methods at
   48,001 frequencies, if budget remains.

The experiment suite has a two-hour shared wall-time limit, including offline
analysis, optimization, and finalist verification. At the cap the child receives
SIGINT, then SIGKILL after an eight-second cleanup allowance if necessary.
Completed records and checkpoints survive. Numerical failures remain in the
schedule and report; configurations are never replaced to make a method succeed.

The offline sampled-spectrum baselines use the original 0.1–5.0 dataset grid.
Their broad-band validation tests extrapolation from that information. During
optimization their frequency fractions apply to the actual 0.1–30 grid. Keep
these distinct when comparing results. Correlation and peak-location accuracy
do not establish optimization success or agreement between sampled frequencies.

`runs/descriptor_suite_full.json` is a subsequent multi-target configuration with
three target seeds, three search seeds, four methods, and 1,000 evaluations per
trial. It is not launched by the pilot; its method list can be adjusted after
reviewing the pilot. Its two-hour cap still applies, so it may need recovery or
a separately chosen budget to complete.

## Timing, logging, and recovery

All durations use monotonic wall time. The suite retains input/resolved configs,
source snapshots and SHA-256 hashes (including the external optimizer), library
versions, dataset manifest, configuration split, descriptor NPZ shards, pairwise
distances, failures, per-mode stability diagnostics, and all statistical outputs.

- `suite.json`, `heartbeat.json`, and `logs/`: commands, phase start/end UTC,
  runtime limits, child statuses, and process output.
- `offline/signature_timings.csv`: every cold signature attempt, including
  failures; repeated calls using fresh caches are logged separately.
- Pairwise NPZ files: distance values, configuration IDs, and raw callback times.
- Trial `timing_samples.json`: every completed objective duration, every signature
  attempt, first 256 raw distance-call durations, distance count/total, and phase
  totals. All distance calls contribute to the aggregate even after the raw-sample
  limit. Nested phase times overlap and must not be summed.
- `timing_events/` and `offline/computation_events.jsonl`: flushed computation
  durations and stability events, including records saved before a later failure.
- Each trial: exact config, live evaluations, loss history, source provenance,
  plots, final spectra/coordinates, and a committed SQLite computation checkpoint.
- `REPORT.md`, CSV summaries, and PNG comparisons: reviewable results, failure
  coverage, timing, and interpretation.

Recovery replays deterministic search with completed computations restored:

```bash
MPLCONFIGDIR=/tmp/eels-matplotlib conda run -n torch python -u \
  -m explore.fastmap_distance.descriptor_suite old_trial/config.json \
  --phase trial --output outputs/new_trial --events outputs/new_trial_events.jsonl \
  --recover-from old_trial
```

Use unchanged code, libraries, and config. The old directory is never overwritten.
Restored and newly computed values are counted separately. A suite can regenerate
its report without rerunning experiments:

```bash
conda run -n torch python -m explore.fastmap_distance.descriptor_suite \
  outputs/suite/config.json --phase report --output outputs/suite
```

Tests use the `analysis` optional dependencies in `pyproject.toml`:

```bash
conda run -n torch python -m unittest discover -v
```

## Plot every saved trial

```bash
MPLCONFIGDIR=/tmp/eels-matplotlib conda run -n torch python \
  -m explore.fastmap_distance.plot_descriptor_runs \
  outputs/descriptor_suite_20261126_approved
```

The command reads saved results without evaluating the forward model. It creates
`plots/all_runs/` with a 24-page PDF, individual four-panel plots, loss/spectrum
contact sheets, comparisons by seed, timing breakdowns, and `INDEX.md`. Failed
trials receive explicit failure pages. Input hashes and plot-generation times
are saved. Existing plot directories are preserved; use `--output` with a new
directory to regenerate a set.
