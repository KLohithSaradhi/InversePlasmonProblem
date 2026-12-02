# Peak objective and paired rerun

The peak experiment uses `runs/descriptor_suite_peaks.json`. It repeats the
eight distances, target, seeds 42/43/44, pool 32, four starts, k=8, and 128 fresh
objective evaluations from the original experiment. The shared two-hour cap,
checkpointing, forward equations, and physical parameters are retained. Existing
MSE-run outputs are preserved. The 1,000-geometry physics/descriptor study is not
regenerated because the forward model and descriptors have not changed.

## Active score

Choose `problem.objective = {"type": "peaks", ...}`. Omitting it retains the
legacy MSE objective. Peak scoring needs SciPy (`.[peaks]` or `.[analysis]`).

The target is processed once. Significant peaks have prominence at least 5% of
the target maximum, with an absolute floor of 1e-8. Candidates use **the same
absolute threshold**, rather than a fraction of their own potentially shrunken
maximum. All significant peaks are used (`top_k: null`). Zero padding includes
one-sided endpoint peaks. Widths are measured at half prominence and converted
to frequency units, including nonuniform grids.

For a target/candidate peak pair, define

```text
position = abs(target_frequency - candidate_frequency) / frequency_span
height   = abs(target_height - candidate_height) / max_target_height
width    = abs(target_width - candidate_width) /
           max(target_width, candidate_width, minimum_frequency_spacing)
pair_cost = 4 * position + 0.2 * height + 0.05 * width
```

Hungarian assignment matches peaks one-to-one, with dummy assignments costing
1.0 per unmatched target peak and 0.25 per unmatched candidate peak. The total
is divided by `max(1, number_of_target_peaks)`; adding candidate peaks cannot
dilute the loss. The score is nonnegative, the target scores zero, and an empty
response against a nonempty target scores one. API defaults allow configuring
all coefficients; the rerun uses the coefficients above. A separate frequency
tolerance of 0.02 is used to report peak precision/recall, not to replace the
continuous frequency-distance term with a binary match.

**Full-spectrum MSE has coefficient zero.** It is not part of peak loss,
candidate acceptance, elites, incumbent selection, stopping, or finalist
selection. Existing distance callbacks are compared unchanged; sampled-spectrum
distances remain embedding distances, rather than the scalar objective.

## Analysis records

Each objective evaluation computes the full spectrum once. Both scores derive
from that spectrum:

- `loss`, `best_objective`: current and best active peak loss.
- `spectrum_mse`, `spectrum_rmse`: original objective for this evaluated candidate,
  logged for analysis only.
- `incumbent_spectrum_mse`, `incumbent_spectrum_rmse`: original score at the
  geometry selected by best peak loss; these need not decrease.
- `analysis_min_spectrum_mse`: the best MSE observed incidentally. It never
  determines the chosen geometry.
- Separate frequency/height/width costs, unmatched penalties, peak counts,
  precision/recall within tolerance, candidate peak lists and assignments.

These records are flushed to `evaluations.jsonl`, with scalar columns in
`loss_history.csv`, and retained in `results.json`. SQLite objective checkpoints
store the full metrics record, so recovery restores the original MSE diagnostics
without extra forward calls. Code, config and numerical-library fingerprints
(including SciPy for peak scoring) prevent incompatible recovery.

The final selected geometry is independently recomputed and its **peak loss**
is checked against the optimizer's scalar result. MSE remains a separate output.
Fine-grid finalist selection also uses peak loss, with both scores re-evaluated
at 48,001 frequencies. Charts label active peak loss explicitly and add a
separate original-MSE analysis sheet.

Run from the repository root:

```bash
MPLCONFIGDIR=/tmp/eels-matplotlib conda run -n torch python -u \
  -m explore.fastmap_distance.descriptor_suite runs/descriptor_suite_peaks.json
```

Tests include a synthetic case where MSE prefers zero response but peak loss
prefers a shifted peak. The optimizer is checked to select by peak loss in that
case; checkpoint replay and full-run CSV/JSON logging are also checked.
