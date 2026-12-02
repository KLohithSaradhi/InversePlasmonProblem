# Single 100-electron run using the 10-electron winner

> Superseded at the user's request by the
> [paired-response backend run](ALGORITHM_100_PAIRED.md). The reference-backend
> run was stopped and its checkpoints preserved; do not resume it by default.

The user stopped the twelve-configuration 100-electron sweep and requested one
run using the best configuration and distance from the 10-electron study.
All three sweep workers stopped; their partial checkpoints remain in the old
archive. That sweep must not be resumed unless requested.

The new run uses the saved confirmation winner, chosen by mean peak loss rather
than by the best isolated screening result:

| Setting | Value |
|---|---|
| Distance | Susceptibility, reference frequency 0.1 |
| Evaluations per round | 16 |
| Total objective evaluations | 256 |
| Seed | 46, from the saved winning trial config |
| Pool / starts / embedding dimensions / k | 32 / 4 / 3 / 8 |
| Local / relocation / restart mixture | 0.5 / 0.3 / 0.2 |
| Electrons / target seed | 100 / 123 |
| Optimization frequencies | 6,001 over 0.1–30 |
| Independent fine check | 48,001 frequencies |
| Objective | Peak assignment loss; original spectrum MSE is analysis-only |

The solver settings exactly match
[the saved 10-electron winner](../../outputs/algorithm_sweep_20261127/winner_config.json).
Only the particle count and necessary target coordinates differ. The fixed
100-electron target is the same as in the stopped sweep: 181 significant peaks.
See [the executable config](../../runs/algorithm_100_best.json) and
[the single-run plan](../../runs/algorithm_100_best_plan.json).

## ETA and verification

A full 100-electron spectrum at the same resolution took 209.66 seconds in the
measured preflight. At that rate, 256 evaluations plus target generation/final
verification take about **15 hours**. Recomputing target and candidate at
48,001 frequencies adds about **one hour**, for **roughly 16 hours total**.
The estimate can change with geometry and host load. It is a compute estimate,
not a promise of wall-clock completion while the machine sleeps.

Live `heartbeat.json` updates the ETA using the median of up to eight actual
objective timings. Cache replay durations below one second are excluded.
The initial ETA uses the preflight measurement. The fine-verification phase is
identified separately. All timings, passive MSE, peak assignments, configs,
source/library provenance, and SQLite checkpoints are retained.

The bounded-memory spectrum calculation passed an exact equality comparison
against the unchunked 100-electron calculation; the existing 87 tests passed.
The new single-run launcher also passed an end-to-end stop/resume test with a
small model: 128 objective evaluations, 28 restored objective values, a fine
check, and generated loss/spectrum/geometry/timing/MSE plots. The smoke's
reduced model is separate from the full-resolution 100-electron calibration.

## Inspect and control

The single run is in
[`outputs/algorithm_100_best_20261127/`](../../outputs/algorithm_100_best_20261127/).

- [Live progress and ETA](../../outputs/algorithm_100_best_20261127/heartbeat.json).
- [Run state and phase timings](../../outputs/algorithm_100_best_20261127/run.json).
- [Persistent process log](../../outputs/algorithm_100_best_20261127_runtime/launcher.log).
- `trial/evaluations.jsonl`: active peak loss, passive MSE, peak lists/assignments.
- `trial/checkpoint.sqlite3`: committed objective/signature computations.
- Final `REPORT.md`, `summary.png`/`.pdf`, `timing_and_MSE.png`/`.pdf`, and fine-grid
  spectrum arrays are generated automatically after completion or interruption.

Launch a new copy from the repository root:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.single_algorithm_run \
  --launch --plan runs/algorithm_100_best_plan.json \
  --output outputs/algorithm_100_best_new
```

Orderly stop:

```bash
touch outputs/algorithm_100_best_20261127/STOP
```

After it exits, resume the same single run:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.single_algorithm_run \
  --launch --resume --output outputs/algorithm_100_best_20261127
```

The code and inputs are frozen in the adjacent `..._runtime/` directory. A
filesystem lock prevents duplicate launches. Interrupted trial directories move
to `attempts/`, and deterministic checkpoint replay retains peak/MSE values.
A completed optimization is preserved if fine verification is interrupted.
The single-run plan has a 48-hour wall-time guard, including downtime. The
machine must remain running to make progress; reboot recovery is explicit.
