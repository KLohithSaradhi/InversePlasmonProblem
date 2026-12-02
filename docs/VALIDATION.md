# Consolidation validation

The script-based replacement is implemented and validated. Deleting the exact
legacy-file list remains subject to the owner's requested final review. Selected
reproducible result examples remain deferred.

| Check | Result |
| --- | --- |
| Pre-migration baseline | 128 tests passed |
| Current working tree | 143 tests and 28 subtests passed in 40.87 seconds |
| Isolated source submission | 127 tests and 28 subtests passed in 22.19 seconds |
| Historical optimization parity | 32 evaluations matched exactly through `execution.run` |
| Forward, optimize, sweep, study, plot, validate | All CLI commands passed in the isolated archive |
| Parallel execution | Two seeds with two workers completed in isolation |
| Study dispatch | All nine study types completed small checks |
| Notebook defaults | Code compiles; outputs cleared; compute opt-in; 1000 electrons disabled |

The isolated archive was extracted under `/tmp` with no legacy source directories
or sibling checkout. An import hook rejected `FastMapSolver`, `problems`, `solvers`,
`explore` and external `fastmap_bbo` imports during the test suite. Its hash manifest
was checked before execution. The 16-test difference is the five legacy coordinator
test files listed for retirement; numerical coverage was migrated to root imports
and the replacement runner has additional contract tests.

The historical prefix comparison checked exact occupied sites, selected loss,
full-spectrum MSE, peak recall and incumbent loss against the original
`fastmap_best_freq5_20261201` run. Config migration tests additionally check implicit
16-evaluation round defaults, paired-backend defaults in historical trial plans,
fixed targets, and unchanged direct-run physics/algorithm settings.

Small checks covered FastMap, random search, random hops, gradient hops, staged
reconstruction, dataset generation/audit, descriptor quality, CCA/permutation
controls, dimension curves, geometry symmetries/resolution, single-electron moves,
electron-count visualization and decoder calibration. No full experimental suite
or paused 100-electron inverse run was restarted.

## Evidence retained locally

- `outputs/repo_cleanup_baseline_20261202T072021Z/`: original source archive, diffs,
  hashes and initial test log.
- `outputs/repo_cleanup_cli_validation/`: small method checks and staged output.
- `outputs/repo_cleanup_study_validation_v2/`: completed dimension, electron-count,
  dataset, audit, correlation and descriptor checks.
- `outputs/repo_cleanup_study_validation_v3/`: geometry, displacement and decoder
  checks.
- `outputs/repo_cleanup_cli_parity/parity.json`: exact historical prefix check.
- `outputs/repo_cleanup_acceptance/`: complete acceptance logs and validation harness.
- `outputs/course_source_candidate.zip`: source-only review candidate. Its code,
  tests and configs match the isolated candidate; final documentation was added
  afterward and the archive manifest was rechecked.

The archive does not include historical raw outputs or selected result examples.
It is a reviewable source candidate, not the final example-curated submission.

## Study-folder layout

Active study code, study-only configs and study notebooks now live under `study/`.
Imports, CLI dispatch, relative config references, source snapshots and archive
contents were updated together. Legacy notebooks are grouped separately under
`study/legacy_notebooks/` until their retirement review; they are excluded from the
submission archive.

After regrouping, all 143 existing tests and 28 subtests passed (55.29 seconds).
Two additional checks cover study source snapshots and archive contents; all four
study-entry tests passed (3.73 seconds). The rebuilt isolated archive passed 129
tests and 28 subtests (23.70 seconds), followed by successful CLI checks including
parallel optimization, dimension studies and electron-count studies.

The current archive is `outputs/course_source_study.zip`. Local settings,
credentials, caches, generated data and runtime metadata are ignored and excluded
from that archive. A scan of Git-visible project text found no tool-authorship
references. Historical outputs remain preserved locally.
