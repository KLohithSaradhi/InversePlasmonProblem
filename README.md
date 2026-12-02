# Inverse plasmon design with FastMap

A script-based course project for finding electron layouts that reproduce a target
FirstEELS spectrum. Run everything from this folder; no editable install or
neighboring FastMap checkout is required.

## Quick start

Python 3.10 or newer on Linux/WSL is required (the coordinator uses POSIX file locks). Install the dependencies in your environment:

```bash
python -m pip install -r requirements.txt
python main.py validate configs/smoke_fastmap.json
python main.py optimize configs/smoke_fastmap.json --output outputs/demo
python main.py plot outputs/demo
```

The smoke config uses three electrons and eight unique evaluations. It checks the
workflow; it is not an optimization benchmark. Full experiment configs retain their
original particle counts and budgets and can be much more expensive.

## Commands

| Command | Purpose | Example input |
| --- | --- | --- |
| `forward` | Compute one layout's spectrum and save timings | `configs/forward_triangle.json` |
| `optimize` | Run the chosen method for the configured seeds | `configs/fastmap_freq5_starts10_halfswap_pool4096_2000.json` |
| `sweep` | Compare variants or matrix axes through the same runner | `configs/smoke_sweep.json` |
| `study` | Run a saved analysis protocol | `study/configs/smoke_dimensions.json` |
| `plot` | Regenerate plots from saved arrays and scalar logs | An output directory |
| `validate` | Validate an optimization config without computing a target | An optimization config |

Commands taking a config accept `--output DIRECTORY`. Use a new directory for each
run. For example:

```bash
python main.py forward configs/forward_triangle.json --output outputs/forward_demo
python main.py optimize configs/smoke_random.json --output outputs/random_demo
python main.py optimize configs/smoke_staged.json --output outputs/staged_demo
python main.py sweep configs/smoke_sweep.json --output outputs/sweep_demo
python main.py study study/configs/smoke_dataset.json --output outputs/dataset_demo
python main.py study study/configs/smoke_dimensions.json --output outputs/dimensions_demo
```

Optimization progress uses **unique objective evaluations**. Timings are logged
separately. When `problem.objective.type` is `peaks`, only peak assignment loss
selects candidates. Full-spectrum MSE and peak recall remain logged for analysis.
MSE is also available as an explicitly selected legacy objective.

The continuous staged reconstruction experiment retains its **MSE objective and
iteration budget**. Its actual forward calls are reported separately; iterations
are not comparable to the unique-evaluation budgets used by the discrete searches.

## Code layout

| Files | Responsibility |
| --- | --- |
| `main.py`, `configuration.py`, `execution.py` | CLI, config checks, shared execution and sweeps |
| `forward.py`, `paired_response.py`, `problem.py` | Reference/paired forward backends and layout constraints |
| `objectives.py` | Peak assignment and MSE scoring |
| `descriptors.py`, `distances.py`, `descriptor_distances.py` | Shared descriptors and cached metrics |
| `fastmap.py`, `optimizer.py`, `mutations.py` | Embedding, search, legal proposals and grid adapter |
| `experiment.py`, `artifacts.py`, `instrumentation.py`, `checkpoint.py` | Evaluation records, timing, provenance and recovery |
| `decoder.py`, `gradient_moves.py`, `staged_reconstruction.py` | Explicit experimental methods |
| `study/` | Study scripts, study-only configs and study notebooks |
| `plotting.py`, `notebooks/` | Saved-result plots and thin interactive entry points |
| `configs/`, `tests/`, `docs/` | Inputs, validation and documentation |

See [configuration options](docs/CONFIGURATION.md), [retirement review](docs/RETIREMENT_PLAN.md),
and [FastMap provenance](docs/FASTMAP_PROVENANCE.md). The old directories are present
only while the final retirement list awaits review. New runs use the root scripts.

## Outputs and recovery

Each optimization creates `config.json`, `provenance.json`, a source snapshot and
one `seed_N/` directory per seed. Each seed records its console log, status,
computation events and target arrays. Its `trial/` contains:

- `evaluations.sqlite3` and `evaluations.jsonl`: unique layouts, spectra, losses,
  analysis metrics and objective times.
- `best.npz`: selected layout, target and selected spectra.
- `results.json`, `heartbeat.json`, `evaluations.csv`: results and progress.
- `summary.png` and `summary.pdf`: spectrum/layout comparison and curves versus evaluations.
- Optional `embeddings/`: per-round FastMap coordinates and active-dimension observations.

Source snapshots are provenance only. The runner never executes them. Resume uses
the current source and rejects changed configs or source hashes:

```bash
python main.py optimize configs/smoke_fastmap.json --resume outputs/demo
```

Completed seeds are retained. Interrupted seeds are archived under `attempts/`
and replayed deterministically using saved objective spectra. Signatures, proposals
and gradients may be recomputed; this is not an exact optimizer-state checkpoint.
Time-dependent gradient schedules can differ after a restart. A `STOP` file in the
run directory requests a cooperative stop between operations; remove it before
explicitly resuming. Staged runs restart their iteration sequence on resume.

The wall limit is checked between operations. An in-flight forward call, embedding,
or staged iteration cannot be preempted safely by that check. Target generation,
independent final verification and optional fine-grid analysis are outside the
search evaluation budget and have their own timing records.

## Studies and notebooks

Open study notebooks under `study/notebooks/`; forward and optimization notebooks remain under `notebooks/`. Computation is opt-in; the notebooks invoke
`main.py` and display saved artifacts. The electron-count notebook prepares the
1000-electron case but leaves execution off by default.

Study types include datasets and audits, descriptor comparisons, PCA/CCA,
embedding-dimension curves, geometry symmetries/resolution checks, single-electron
displacements, electron-count spectra and decoder calibration. Historical
embedding studies with `visited` or `mutation_pool` cohorts require the archived
pilot named in their config. `smoke_dimensions.json` uses independent uniform
samples and requires no historical runs.

## Validation and submission

```bash
python -m pytest -q
python submission.py --output outputs/course_source.zip
```

The archive uses an explicit source allowlist. It excludes the multi-gigabyte
historical outputs, caches, neighboring checkouts and retired command trees.
Original coordinator tests pending retirement are excluded; the archive retains
numerical tests and tests for the replacement runner. A hash manifest lists every
included file. Historical configs under `tests/fixtures/` are numerical regression
inputs, not supported commands.

Selection of reproducible result examples is deferred. The source archive can be
validated now; it is not the final example-curated course submission.
