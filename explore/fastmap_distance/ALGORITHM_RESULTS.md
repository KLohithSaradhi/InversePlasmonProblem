# Susceptibility algorithm exploration — November 27, 2026

**16 evaluations per round** had the lowest confirmation mean peak loss: **0.065941**, compared with **0.071260** for the baseline (7.5% reduction). This compares the same fresh seeds and the same 256-evaluation budget. The ranking uses mean peak loss, independently of MSE.

All **42 optimizer runs and 6,144 retained objective evaluations** completed, with no failed trials. Two finalists were independently checked on 48,001 frequencies. The shared elapsed time was **54.1 minutes** (17:15–18:09 PST), within the original two-hour cap.

One external execution-session termination interrupted three attempts during screening. Their artifacts were retained; unfinished runs were restarted with the same seeds. All 28 previously logged loss/MSE pairs reproduced exactly after restart. These 28 repeated, logged evaluations are separate from the 6,144 retained evaluations; in-flight unlogged work is not inferred. Shared elapsed time includes the interruption and recovery.

## Protocol

Susceptibility was fixed because it had the lowest mean and median peak loss in the preceding distance pilot. The reference frequency remains 0.1. The physics, target geometry, grid, spectral broadening and peak objective were unchanged: 10 particles, a 0.05 spatial grid, 6,001 optimization frequencies over 0.1–30, gamma=0.01, and all 21 significant target peaks. Full-spectrum MSE has zero optimization weight and is retained for analysis.

Twelve configurations each received 128 evaluations on seeds 42, 43 and 44. The baseline and the two best challengers by mean peak loss then received 256 evaluations on fresh seeds 45 and 46. A configuration changes one setting or one proposal-mixture block at a time. The selected challengers were pool64, short_rounds. See [the registered design](ALGORITHM_SWEEP.md) for every override.

## Fresh-seed confirmation

| Configuration | Seed 45 loss | Seed 46 loss | Mean loss | Mean strict recall | Mean analysis MSE | Mean process seconds |
|---|---:|---:|---:|---:|---:|---:|
| 16 evaluations per round | 0.068134 | 0.063747 | 0.065941 | 4.8% | 1.151475 | 320.2 |
| Previous baseline | 0.077161 | 0.065359 | 0.071260 | 7.1% | 1.086599 | 327.1 |
| Pool 64 | 0.064200 | 0.089072 | 0.076636 | 7.1% | 1.187613 | 335.9 |

The winner improved peak loss on 2/2 fresh seeds. Its mean strict recall was 4.8%, versus 7.1% for baseline. A lower assignment loss therefore must not be read as improved tolerance-level peak accuracy.

Two confirmation seeds and one target give an exploratory comparison. They do not establish a general ranking or characterize configuration interactions. The baseline also received the larger confirmation budget, so gains over 128-evaluation screening must not be attributed to the configuration alone.

## Screening

| Configuration | Seed 42 loss | Seed 43 loss | Seed 44 loss | Mean loss | Mean strict recall |
|---|---:|---:|---:|---:|---:|
| Pool 64 | 0.073510 | 0.048307 | 0.100163 | 0.073994 | 14.3% |
| 16 evaluations per round | 0.096396 | 0.053882 | 0.083464 | 0.077914 | 14.3% |
| More relocations/restarts | 0.084584 | 0.058419 | 0.102015 | 0.081673 | 11.1% |
| 8 embedding dimensions | 0.064336 | 0.059931 | 0.121878 | 0.082048 | 6.3% |
| Previous baseline | 0.064336 | 0.059931 | 0.128084 | 0.084117 | 7.9% |
| 16 nearest neighbors | 0.064336 | 0.059931 | 0.128084 | 0.084117 | 7.9% |
| More local moves | 0.112012 | 0.049000 | 0.094348 | 0.085120 | 3.2% |
| No forced incumbent retention | 0.070928 | 0.055861 | 0.129223 | 0.085338 | 4.8% |
| Parent temperature 0.1 | 0.093191 | 0.051063 | 0.114878 | 0.086377 | 9.5% |
| Keep 25% of terminal elites | 0.093191 | 0.059931 | 0.121727 | 0.091616 | 6.3% |
| Reuse embedding | 0.096099 | 0.055861 | 0.128084 | 0.093348 | 6.3% |
| 8 search starts | 0.161565 | 0.067086 | 0.114873 | 0.114508 | 6.3% |

All three baseline runs reproduced the preceding study. Doubling k from 8 to 16 produced identical evaluated-loss trajectories for all three seeds at this budget; the larger neighborhood did not improve the result. Eight starts split the same round budget into smaller per-start quotas; the mean result was worse than with four starts. These are observations at the tested budgets, rather than universal parameter rules.

At the same 128-evaluation spectrum budget, the baseline considered a mean 152.3 susceptibility signatures, versus 267.7 for pool 64 and 235.0 for short rounds. Both screening finalists therefore explored more cheap descriptor candidates per expensive objective evaluation. This suggests candidate coverage as a mechanism to investigate, rather than proving it generalizes.

## Independent fine-grid checks

Each configuration below uses its best confirmation seed for the illustrated geometry. Configuration ranking uses the full paired-seed mean, rather than this best seed.

| Run | Coarse loss | Fine loss | Peaks within 0.02 | Mean assigned frequency error | Analysis MSE |
|---|---:|---:|---:|---:|---:|
| confirmation_baseline_seed46 | 0.065359 | 0.064691 | 2/21 | 0.356308 | 1.029871 |
| confirmation_short_rounds_seed46 | 0.063747 | 0.062267 | 2/21 | 0.336405 | 1.132959 |

A low dimensionless peak loss does not establish accurate reconstruction at the linewidth scale. Strict recall uses an absolute 0.02 frequency tolerance, with gamma=0.01. Inspect the fine-grid overlays and frequency-error panels alongside the scalar loss.

## Timing and validation

The median objective-time fraction across the 42 successful runs was **95.0%** of whole-process time; susceptibility signatures accounted for **0.60%**. Each seed block used one dedicated physical core and one Torch/BLAS thread; configurations were run serially in randomized order within a seed. Screening ran three seed blocks concurrently and confirmation two. Compare configurations within each phase; phase budgets and concurrency differ, and historical sequential timings used different resource conditions. Whole-process times include Python startup, while trial metadata reports the narrower recorded run interval.

**82 tests passed.** The final artifact audit checked all 6,144 retained evaluations, peak-component sums, peak-selected incumbents, candidate/incumbent/passive-minimum MSE logs, saved-spectrum MSE, SQLite metrics, signature cache counts, fixed physics/objective/distance, held-out selection, fine finalist selection, CPU pairing, source hashes, and 42 pages of individual plots. **248 accepted peak improvements increased MSE**, confirming that MSE did not veto those improvements.

## Saved artifacts

- [Full report](../../outputs/algorithm_sweep_20261127/REPORT.md) and [all 42 individual-run plots, PDF](../../outputs/algorithm_sweep_20261127/plots/all_runs.pdf).
- [Screening convergence](../../outputs/algorithm_sweep_20261127/plots/screening_convergence.png) and [confirmation summary](../../outputs/algorithm_sweep_20261127/plots/confirmation_summary.png).
- [Original-MSE analysis](../../outputs/algorithm_sweep_20261127/plots/confirmation_mse_analysis.png).
- [Every run](../../outputs/algorithm_sweep_20261127/run_summary.csv), [paired comparisons](../../outputs/algorithm_sweep_20261127/paired_comparisons.csv), and [algorithm diagnostics](../../outputs/algorithm_sweep_20261127/algorithm_diagnostics.csv).
- [Winner trial config](../../outputs/algorithm_sweep_20261127/winner_config.json), copied from `confirmation_short_rounds_seed46` for exact reproduction.
- [Artifact audit](../../outputs/algorithm_sweep_20261127/validation/artifact_audit.json), [interruption audit](../../outputs/algorithm_sweep_20261127/validation/interruption_audit.json), and [file checksums](../../outputs/algorithm_sweep_20261127/artifact_checksums.json).
- [Fine-grid overlay: confirmation_baseline_seed46](../../outputs/algorithm_sweep_20261127/plots/fine_confirmation_baseline_seed46.png).
- [Fine-grid overlay: confirmation_short_rounds_seed46](../../outputs/algorithm_sweep_20261127/plots/fine_confirmation_short_rounds_seed46.png).

Each trial retains input/resolved configs, complete peak/MSE evaluation records and assignments, source/library provenance, timing samples, SQLite checkpoints and its individual plot. Runtime optimizer, forward-model, distance and objective implementations were unchanged in this exploration.
