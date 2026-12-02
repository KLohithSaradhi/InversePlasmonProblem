# 100-electron algorithm sweep

> Stopped at the user's request. All three workers exited. The active replacement is
> [one run of the 10-electron winner](ALGORITHM_100_SINGLE.md).

This repeats the 10-electron algorithm experiment with 100 electrons. The user
approved the exact 42-run schedule as a long, resumable run after a timing probe
showed that it would not fit the previous two-hour cap. The new wall-time guard
is seven days, including downtime. The revised estimate is about six days: three seed blocks run concurrently
during screening and two during confirmation. Geometry-dependent cost and host
load can change it.

## Fixed experiment

- The same twelve configurations, screening seeds 42–44 at 128 evaluations each,
  and fresh confirmation seeds 45–46 at 256 evaluations each for baseline plus
  the two best screening challengers: **42 runs, 6,144 objective evaluations**.
- Susceptibility distance at reference frequency 0.1; the same peak objective,
  physical parameters, proposal settings, spatial bounds/grid, and frequency
  grid of 6,001 points over 0.1–30. Original MSE is analysis-only with zero
  selection weight. The two newly selected finalists receive 48,001-point verification.
- A fixed 100-electron target sampled without replacement from the 441 grid
  sites with target seed 123, matching the target convention of the existing
  `fastmap_grid_100.json`. Its explicit coordinates are saved in the new base
  config. The old 10-electron coordinates cannot define a 100-electron target.
- Absolute algorithm settings are unchanged: for example, a relocation still
  moves at most three electrons, now a smaller fraction of the system.
- Susceptibility was chosen from the preceding 10-electron pilot. Its ranking
  against other distances has not been re-established at 100 electrons.

Inputs: [plan](../../runs/algorithm_sweep_100.json),
[fixed base](../../runs/algorithm_sweep_100_base.json).
The original 10-electron input files and archives are preserved.

## Preflight and memory

The full 100-electron target spectrum took **209.66 seconds** on one CPU, with
**181 significant target peaks**, zero target self-loss, and **630,096 KiB**
peak process RSS. See the
[full-resolution preflight](../../outputs/algorithm_sweep_100_preflight_20261127/full_resolution_target.json).
A 100-frequency probe took 3.42 seconds; extrapolation is an estimate, rather
than a completed optimizer measurement.

The spectrum-only path now processes frequency chunks whose three retained
complex matrices total at most 32 MiB (69 frequencies per chunk at N=100).
This avoids retaining roughly 2.88 GB of intermediate matrices for each full
spectrum, or about 23 GB for a fine-grid spectrum. It computes every frequency
with the same forward function, formulas and precision. The public full
forward-results path still returns all requested intermediates.

An exact equality test compared chunked and unchunked 100-electron spectra,
including frequency order. **87 tests passed.** A detached end-to-end smoke test
interrupted and resumed an eight-run miniature experiment: two completed trial
results were unchanged, 22 cached objective evaluations were restored, and all
eight runs plus two fine checks finished. The smoke uses three electrons and
small frequency/evaluation budgets; the dense-spectrum equivalence and full
100-electron target are separate checks.

## Run, inspect, stop and resume

The launched output is
[`outputs/algorithm_sweep_100_20261127/`](../../outputs/algorithm_sweep_100_20261127/).
The coordinator and all later workers execute a frozen copy of the local code,
FastMapBBO, configs and tests in the adjacent `..._runtime/` directory. Editing
the working repository therefore cannot change an experiment partway through.
Each seed stays on one physical CPU, with one Torch/BLAS thread. A filesystem
lock prevents two coordinators from running the same sweep simultaneously.

Launch a new experiment from the repository root:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.long_algorithm_sweep \
  --launch --config runs/algorithm_sweep_100.json \
  --output outputs/algorithm_sweep_100_new
```

Inspect [`heartbeat.json`](../../outputs/algorithm_sweep_100_20261127/heartbeat.json),
[`sweep.json`](../../outputs/algorithm_sweep_100_20261127/sweep.json), and the
[coordinator log](../../outputs/algorithm_sweep_100_20261127_runtime/launcher.log).
Per-trial `evaluations.jsonl`, `run.log`, `timing_samples.json`, timing events,
configs, peak/MSE records and SQLite checkpoints are retained. The first logged
objective follows target generation and the first candidate spectrum, so a
worker can run for several minutes before its first evaluation appears.

The report and all completed-run plots refresh after each completed trial;
they may first appear after several hours. Final reports include screening and
confirmation separately, elapsed-time curves, passive MSE, strict peak recall,
and a PDF of all completed runs. A lower assignment loss alone does not prove
accurate reconstruction at a 0.02 peak tolerance. The 181-peak target also means
normalized scalar losses are not directly interchangeable with the earlier
21-peak target's losses.

Request an orderly stop:

```bash
touch outputs/algorithm_sweep_100_20261127/STOP
```

After the coordinator exits, resume with:

```bash
/home/lohith/miniconda3/envs/torch/bin/python -m explore.fastmap_distance.long_algorithm_sweep \
  --launch --resume --output outputs/algorithm_sweep_100_20261127
```

Completed trials remain intact. Incomplete attempts move to `attempts/`; their
SQLite caches replay the deterministic search without recomputing saved
objective/signature values. The first target calculation and any uncommitted
in-flight spectrum can be recomputed. Every interrupted attempt, log and timing
record is retained. Recovery checks frozen source hashes, inputs and library
versions. Fine checks restart if interrupted. Resume removes the STOP marker.
Recorded whole-process times for resumed jobs describe the resumed process;
previous attempt timings remain separate rather than being silently merged.

The machine must remain running for background computation to progress. Resume
is explicit after a machine/session interruption; there is no reboot service.
