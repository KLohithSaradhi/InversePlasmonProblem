# Script-based consolidation

## Approved decisions

- Ordinary scripts with `python main.py forward|optimize|sweep|study|plot`.
- Shared modules for physics, geometry, objectives, distances, mutations,
  FastMap, experiment execution, artifacts, plotting, and studies.
- Retain both forward backends, all seven distance functions, peak/MSE
  objectives, standard mutations, random search, and the existing studies.
- Retain decoder, gradient-ranked, and staged methods as explicit experimental
  options. They must use the same scoring and artifact infrastructure.
- The owner confirmed that the neighboring FastMapBBO repository is also theirs;
  its required implementation may be consolidated here with provenance.
- Keep historical raw outputs locally. Include compact reproducible examples
  in a separately built submission archive.
- Confirm additional design, behavior, dependency, or deletion decisions before
  applying them. No numerical behavior changes are part of consolidation.

## Baseline and preservation

The pre-migration source, notebooks, configs, tests, adjacent FastMapBBO source,
working-tree diff, staged diff, and file hashes are recorded in
`outputs/repo_cleanup_baseline_*/`. Existing staged and untracked work is retained.
Historical `outputs/` directories are not edited by the migration.

Before source migration, all 128 existing tests passed in 19.811 seconds.
The baseline test log and validation record are included with the source backup.

The adjacent FastMapBBO HEAD at design approval was
`aa261559a053825ce5e55714534d3f49adb7231c`; the baseline archive records actual
source bytes, including differences from that commit.

## Proposed migration ownership

| Canonical script | Existing implementation to consolidate |
| --- | --- |
| `forward.py` | `problems/plasmon/forward.py`, `paired_response.py` |
| `problem.py` | `problems/base.py`, `problems/plasmon/problem.py`, grid codec |
| `objectives.py` | `problems/plasmon/objectives.py`, shared analysis metrics |
| `distances.py` | Core descriptors and cached distance adapters |
| `mutations.py` | Mixed grid sampler and mutation dispatch |
| `fastmap.py` | Required FastMapBBO embedding/search core and grid adapter |
| `experiment.py` | Existing single-run/sweep/trial lifecycles |
| `artifacts.py` | SQLite storage, atomic streaming JSON, hashes, resume metadata |
| `plotting.py` | Shared plots and result loading |
| `study/run.py` | Distance, dimension, displacement, electron-count studies |
| Experimental scripts | Existing decoder, gradient moves, staged reconstruction |

## Current migration status

- Root scripts own physics, objectives, descriptors, all seven distances, legal
  mutations, the in-repository FastMap engine and experimental methods.
- Shared CLI execution covers forward passes, all search methods, sweeps, studies
  and saved-result plots. Run controls use the approved top-level schema.
- Optimization configs live under `configs/`; study configs live under
  `study/configs/`. Historical regression inputs remain as
  fixtures; new targets are explicit and independent of archived case files.
- Thin notebooks under `notebooks/` and `study/notebooks/` invoke shared code; 1000-electron execution
  stays off by default. The geometry study no longer duplicates forward equations.
- All retained study dispatches passed small smoke runs. Targeted objective,
  spectrum-distance and recovery checks passed after backend defaults were fixed.
- The full current-tree and isolated submission checks are recorded separately in
  `docs/VALIDATION.md` when complete.
- Historical reports are copied under `docs/history/`. No old command files have
  been deleted. The exact proposed retirement list is in `RETIREMENT_PLAN.md`.
- Example selection remains deferred. The archive builder produces a source-only
  candidate, not the final example-curated submission.

## Additional approved behavior

- Random search counts unique layouts, using the same cached-evaluation accounting as FastMap.
- The continuous staged solver retains MSE acceptance and `run.iteration_budget`.

## Acceptance criteria

- Install dependencies with `python -m pip install -r requirements.txt`.
- Run each retained feature through the same entry script and shared code.
- Run from a clean copy without a sibling checkout or absolute user paths.
- Notebook calculations call shared code or consume its saved results.
- Preserve peak-loss selection and analysis-only MSE in existing peak configs.
- Verify migrated settings and deterministic candidate/loss prefixes against
  the baseline; compare reference/paired numerics with existing tests.
- Preserve unique-evaluation counting and exclude verification calls from it.
- Use bounded-memory exports, hashing, and scalar report readers.
- Smoke-test the submission archive independently of the working checkout.
