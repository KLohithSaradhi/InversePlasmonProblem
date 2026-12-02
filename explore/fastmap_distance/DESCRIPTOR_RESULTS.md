# Descriptor pilot results — November 26, 2026

**Recommendation:** keep susceptibility as the practical default for the current
full-spectrum MSE objective. The 50%-sampled-spectrum distance has a slightly
better median RMSE, but susceptibility has the better mean and best individual
result at substantially lower runtime. The new frequency-distribution distances
did not improve optimization in this bounded pilot. Three seeds and one target
do not establish a general ranking.

The approved suite ran for **3,941.65 seconds (65.7 minutes)**, within its two-hour
cap. All 24 trials were attempted: **21 completed 128 objective evaluations each**
(2,688 total), while the three f-sum trials failed during signature construction.
The dataset study used all 1,000 configurations, 20,000 development pairs, 19,900
held-out pairs, and 100 configuration-level bootstrap replicates. Fifty held-out
configurations were independently checked at 6,001 frequencies over 0.1–30.
Two finalist runs were verified at 48,001 frequencies.

Implementation checks: **67 tests passed** in 6.246 seconds. They include
independent finite-temperature response, f-sum and determinant identities,
Wasserstein checks against SciPy, particle invariance, checkpoint replay, an
end-to-end study, and timeout handling. `git diff --check` also passed.

## Optimization and time

Each successful run used the same target, pool of 32, four starts, k=8, 128 fresh
objective evaluations, and one of search seeds 42, 43, 44. The objective remained
full-spectrum MSE at the original 6,001 frequencies. Method order was randomized
within each seed. Times include setup, signatures, objectives, verification,
logging and plot generation.

| Distance | Median RMSE | Median run seconds |
|---|---:|---:|
| 50% spectrum | 0.837861 | 247.58 |
| Susceptibility | 0.841884 | 157.04 |
| 10% spectrum | 0.847940 | 176.03 |
| Full Casida | 0.853920 | 156.63 |
| Compressed Casida, 3 bins | 0.853920 | 155.43 |
| Bare transitions | 0.853920 | 157.33 |
| Coulomb eigenvalues | 0.853920 | 159.59 |
| f-sum | failed on every seed | failure times retained |

Susceptibility's mean RMSE was **0.837704**, compared with **0.846662** for
50% spectrum, whose median runtime was about **1.58 times** as long. Casida,
compressed Casida, bare transitions and Coulomb eigenvalues reached identical
best geometries on each seed, although their evaluation orders differed.

This is **not a successful reconstruction** of the target spectrum. The best
observed run, susceptibility at seed 43, had optimization-grid RMSE **0.820928**
and fine-grid RMSE **0.820999**. Its strongest detected peaks were near 13.331,
15.864 and 22.207, while the target's four strongest were near 2.884, 4.422,
4.956 and 7.565. The best 50% spectrum run had grid/fine RMSE **0.835991 /
0.836062**. Agreement between grids establishes that the reported error is
reproducible; it does not establish a good fit. Peak/intensity agreement and the
effect of an MSE objective dominated by many low-loss frequencies need further
study before interpreting these runs as inverse-design success.

## Descriptor quality and construction cost

| Descriptor | Median cold signature ms | Held-out Spearman vs stored-spectrum RMSE |
|---|---:|---:|
| Full Casida | 2.0640 | -0.0069 |
| Compressed Casida, 3 bins | 1.8644 | -0.0243 |
| f-sum, valid subset | 1.5253 | -0.0600 |
| Bare transitions | 1.3924 | -0.0066 |
| Coulomb eigenvalues | 1.2596 | -0.0222 |
| Susceptibility | 1.1261 | 0.6886 |
| 10% spectrum | 3.4339 | 0.3712 |
| 50% spectrum | 11.4827 | 0.7622 |

These cold construction times use the archived **100-frequency, 0.1–5.0** grid
for sampled-spectrum methods and exclude dataset loading and checkpoint I/O.
Optimization timings above use the **6,001-frequency, 0.1–30** grid and include
durable logging. They measure different workloads. Phase timings are nested,
so their totals must not be added together.

Full Casida located the strongest peaks accurately: mean directed peak error
was approximately **0.00123 frequency units**, below the fine-grid spacing of
0.004983. The maximum relative transition-response and f-sum identity errors
were **4.21e-16** and **1.84e-15**. The PDF's off-diagonal f-sum sign was corrected
to `H_ab * rho_ab` for this repository's negative hopping, and actual Fermi
occupations were used instead of imposing half filling.

Accurate resonances did not produce a useful all-mode Wasserstein distance:
Casida recall at 10 was **0.053**, close to the random-neighbor expectation
10/199 = 0.0503. Charge-norm weighting and six-bin compression did not resolve
the poor correlation. The directed peak metric also rewards many predictions;
the padded symmetric metric exposes this when comparing approximately 37.5
Casida modes with the four strongest observed peaks.

F-sum was unstable on **532 of 1,000** dataset configurations under the existing
physical parameters. Negative squared frequencies were logged explicitly,
with no resampling or physical-negative clipping. Its correlations therefore
use fewer pairs; common-valid and Coulomb-definiteness tables are retained.

## Artifacts and follow-up

- [Generated report](../../outputs/descriptor_suite_20261126_approved/REPORT.md)
- [All configs, raw arrays, timings, checkpoints and logs](../../outputs/descriptor_suite_20261126_approved/)
- [Optimization comparison](../../outputs/descriptor_suite_20261126_approved/optimization_comparison.png)
- [Per-trial summary](../../outputs/descriptor_suite_20261126_approved/optimization_summary.csv)
- [Timing guide and reproduction commands](DESCRIPTORS.md)

The archive includes exact source snapshots and hashes, library/hardware
provenance, the dataset manifest and checksums, configuration split, individual
signature and objective durations, distance-call totals and the first 256 raw
distance durations per trial, pairwise timing arrays, statistical outputs,
failure events, and SQLite recovery checkpoints. A final artifact audit checks
budget counts, durable records, configs and raw event streams.

The prepared, **unexecuted** [multi-target config](../../runs/descriptor_suite_full.json)
compares Casida with susceptibility and both sampled-spectrum baselines on
three new targets. Its baseline list includes 10% spectrum following this
pilot. Visibility-aware mode selection and peak/intensity objectives are
separate follow-up experiments; they were not added to this approved suite.
