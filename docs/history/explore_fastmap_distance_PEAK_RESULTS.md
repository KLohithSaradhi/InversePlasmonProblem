# Peak-objective rerun — November 26–27, 2026

The new experiment **optimized peak assignment loss alone**. The original
full-spectrum MSE was logged for analysis and had **weight zero** in candidate
ranking, acceptance, elites, incumbent selection and finalist selection.

All 24 trials were attempted in **3,815.80 seconds (63.6 minutes)**. Twenty-one
completed 128 evaluations each (**2,688 evaluations**); the three f-sum trials
failed on the same descriptor instabilities as before. Two peak-loss finalists
were independently recomputed at 48,001 frequencies. The 24-page PDF, individual
plots, timing plots, original-MSE analysis sheets and paired comparison are saved.

## Paired results

The previous MSE-selected final geometry and new peak-selected final geometry
were rescored under identical peak settings for each distance/seed pair:

| Measure, mean over 21 paired successful runs | Old MSE-selected fit | New peak-selected fit |
|---|---:|---:|
| Peak assignment loss | 0.813759 | 0.097287 |
| Original spectrum MSE, analysis only | 0.722685 | 1.155803 |
| Significant candidate peaks | 9.29 | 21.00 |
| Target peaks within 0.02 frequency units | 1.36% | 5.44% |

Peak loss improved in **all 21 pairs**. The new objective avoids the old search's
suppression of spectral response, but **this is not a successful precise peak
reconstruction**. The strict match fraction remains low. A low dimensionless
assignment loss must not be read as a high percentage of peaks within a linewidth.

Both new finalists have 21 significant peaks, but on the fine grid the
compressed-Casida finalist matches only **2/21** within 0.02, with mean assigned
frequency error **0.2358**; the Coulomb-eigenvalue finalist matches **1/21**, with
mean assigned error **0.2678**. The broadening parameter is gamma=0.01. Close-up
plots expose offsets that are hard to see on the full 0.1–30 frequency axis.
Assignment is global and includes height/width costs; a nearby candidate peak
can be assigned to another target peak.

The comparison uses the **final geometry chosen by each objective**, not the
best peak loss anywhere along the old trajectory: old per-evaluation spectra
were not stored. All new evaluations retain peak lists, assignments and both
scores for further analysis.

## Distance comparison under the new objective

| Distance | Median peak loss | Median original MSE | Median recorded wall seconds |
|---|---:|---:|---:|
| Susceptibility | 0.064336 | 1.143083 | 172.20 |
| 10% spectrum | 0.083577 | 1.218296 | 175.91 |
| 50% spectrum | 0.097504 | 1.218831 | 247.00 |
| Full Casida | 0.099146 | 1.148175 | 157.04 |
| Bare transitions | 0.108378 | 1.096027 | 157.78 |
| Coulomb eigenvalues | 0.138318 | 1.146699 | 157.80 |
| Compressed Casida, 3 bins | 0.140628 | 1.171986 | 158.37 |
| f-sum | failed on all three seeds | no objective evaluations | failures logged |

Susceptibility had the lowest median peak loss in this pilot. The lowest
individual loss was compressed Casida at seed 43: **0.051905** on the optimization
grid and **0.050374** on the fine grid. The second-best method by its best observed
run was Coulomb eigenvalues: **0.058617 / 0.057019**. These two methods were selected
for fine verification by peak loss, independently of MSE. Three seeds and one
target do not establish a general ranking.

## Definition and verification

The objective uses one-to-one Hungarian assignment between significant peaks.
The rerun's pair cost is

```text
4 * abs(f_target-f_candidate) / frequency_span
+ 0.2 * abs(height_target-height_candidate) / target_maximum
+ 0.05 * abs(width_target-width_candidate) / max(widths, minimum_grid_spacing)
```

Unmatched targets cost 1.0 each; unmatched candidates cost 0.25 each. The total
is divided by the fixed target count, preventing added peaks from diluting the
score. Both spectra use an absolute prominence threshold fixed from the target:
5% of its maximum, with a floor of 1e-8. All 21 significant target peaks were used.
The target scores zero and a zero response scores one. Full-spectrum MSE is not
part of this formula. The 0.02 frequency tolerance is a separate precision/recall
diagnostic, rather than a binary optimization term. See [the full definition](PEAK_OBJECTIVE.md).

**78 tests passed** in 8.782 seconds, including an opposite-ranking case where
MSE prefers zero response but peak loss prefers a shifted peak. Optimizer
selection, single-spectrum evaluation, full-run CSV logging and checkpoint
replay are tested. The final artifact audit checked all 2,688 evaluations:

- Active losses equal the sum of peak components, with no MSE term.
- Running incumbents are selected by minimum peak loss.
- Per-candidate MSE, incumbent MSE and passive minimum MSE are consistent.
- Durable checkpoint metrics match every logged objective/MSE pair.
- **124 accepted peak improvements increased MSE**, providing direct evidence
  that MSE did not veto those improvements.
- Every config matches its old counterpart except `problem.objective`;
  method order, seeds, target, physical model, sampling and budgets match.
- Runtime source hashes match the archived implementation; fine finalists
  were selected by peak loss.

## Analysis files and plots

Each trial's `evaluations.jsonl` and `loss_history.csv` contain:

- `loss`, `best_objective`: active peak loss and running minimum.
- `spectrum_mse`, `spectrum_rmse`: the old objective for that evaluated candidate.
- `incumbent_spectrum_mse`, `incumbent_spectrum_rmse`: old scores at the geometry
  selected by peak loss. These can rise.
- `analysis_min_spectrum_mse`: minimum MSE incidentally observed; never used for selection.
- Peak-loss components, counts, tolerance precision/recall, peak lists and assignments
  (nested details are in JSONL/results; scalar fields are also in CSV).

Artifacts:

- [Paired old-versus-new comparison](../../outputs/descriptor_suite_peaks_20261126_approved/objective_comparison/REPORT.md)
- [All 24 runs: PDF](../../outputs/descriptor_suite_peaks_20261126_approved/plots/all_runs/all_24_runs.pdf)
- [Peak-loss curves by seed](../../outputs/descriptor_suite_peaks_20261126_approved/plots/all_runs/comparison_by_seed.png)
- [Original MSE, analysis only](../../outputs/descriptor_suite_peaks_20261126_approved/plots/all_runs/all_mse.png)
- [Fine-grid peak closeups](../../outputs/descriptor_suite_peaks_20261126_approved/objective_comparison/peak_closeups.png)
- [Every paired result: CSV](../../outputs/descriptor_suite_peaks_20261126_approved/objective_comparison/paired_runs.csv)
- [Full output archive](../../outputs/descriptor_suite_peaks_20261126_approved/)
- [Run config](../../runs/descriptor_suite_peaks.json)

The old MSE-run archive was preserved. Reproduce the peak experiment using the
new config and its recorded code/library versions. Input/resolved configs,
raw timing records, checkpoint databases, source hashes/snapshots, test logs,
audits and plot-generation provenance are retained.
