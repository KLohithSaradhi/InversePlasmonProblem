# Final retirement review

Status: **proposed, no files on this list have been deleted**.

The owner approved retiring old commands. This is the exact final list promised
before deletion. The replacements are ordinary root scripts called by `main.py`.

| Old path | Replacement |
| --- | --- |
| `FastMapSolver/` source/CLI/notebook | `fastmap.py`, `optimizer.py`, `execution.py`, `notebooks/optimization.ipynb` |
| `problems/` | `problem.py`, `forward.py`, `paired_response.py`, `objectives.py`, `descriptors.py` |
| `solvers/`, root `inverse.py` | `solver_types.py`, `random_search.py`, `staged_reconstruction.py` |
| `runs/` | `configs/`; regression inputs preserved in `tests/fixtures/` |
| `explore/` source/old notebooks | `study/`, `study/notebooks/` |
| Legacy notebooks | Replacement notebooks under `notebooks/` and `study/notebooks/` |
| Five old coordinator test files | Numerical tests migrated to canonical imports; replacement execution contracts in `tests/test_shared_runner.py`; chunking check in `tests/test_paired_backend.py` |

Historical Markdown reports are copied to `docs/history/`. They describe past
experiments and can mention retired paths. They are not current command guides.
The baseline archive preserves original source bytes and original test files.
The pure numerical regression tests remain; this does not remove descriptor,
distance, objective, decoder, gradient, backend, or staged-solver coverage.

Deletion will target **only the enumerated files**, not entire directories. Raw
outputs, data, analysis caches and frozen historical runtimes are preserved locally.
New commands never execute frozen runtimes. Curated submission examples are still
deferred by the owner.

The machine-readable [manifest](retirement_manifest.json) records the same list,
plus the temporary import aliases/embedded old entry guards to remove afterward.

## Exact file list

- `FastMapSolver/README.md`
- `FastMapSolver/__init__.py`
- `FastMapSolver/__main__.py`
- `FastMapSolver/checkpoint.py`
- `FastMapSolver/descriptors.py`
- `FastMapSolver/distance.py`
- `FastMapSolver/embedding_decoder.py`
- `FastMapSolver/instrumentation.py`
- `FastMapSolver/optimizer.py`
- `FastMapSolver/plot_runs.ipynb`
- `FastMapSolver/plotting.py`
- `FastMapSolver/run_io.py`
- `FastMapSolver/sampling.py`
- `FastMapSolver/worker.py`
- `study/legacy_notebooks/electron_count_spectra.ipynb`
- `explore/__init__.py`
- `explore/electron_count_spectra.py`
- `explore/fastmap_distance/ALGORITHM_100.md`
- `explore/fastmap_distance/ALGORITHM_100_PAIRED.md`
- `explore/fastmap_distance/ALGORITHM_100_SINGLE.md`
- `explore/fastmap_distance/ALGORITHM_RESULTS.md`
- `explore/fastmap_distance/ALGORITHM_SWEEP.md`
- `explore/fastmap_distance/DESCRIPTORS.md`
- `explore/fastmap_distance/DESCRIPTOR_RESULTS.md`
- `explore/fastmap_distance/DIMENSION_OPTIMIZATION.md`
- `explore/fastmap_distance/DIMENSION_OPTIMIZATION_RESULTS.md`
- `explore/fastmap_distance/DIMENSION_RESULTS.md`
- `explore/fastmap_distance/DISTANCE_DIMENSION_COMPARISON.md`
- `explore/fastmap_distance/DISTANCE_DIMENSION_RESULTS.md`
- `explore/fastmap_distance/EMBEDDING_DECODER.md`
- `explore/fastmap_distance/EMBEDDING_DECODER_RESULTS.md`
- `explore/fastmap_distance/GRADIENT_PILOT.md`
- `explore/fastmap_distance/GRADIENT_RESULTS.md`
- `explore/fastmap_distance/PEAK_OBJECTIVE.md`
- `explore/fastmap_distance/PEAK_RESULTS.md`
- `explore/fastmap_distance/README.md`
- `explore/fastmap_distance/__init__.py`
- `explore/fastmap_distance/algorithm_sweep.py`
- `explore/fastmap_distance/algorithm_sweep_report.py`
- `explore/fastmap_distance/band_limited_run.py`
- `explore/fastmap_distance/band_limited_suite.py`
- `explore/fastmap_distance/compare_peak_objectives.py`
- `explore/fastmap_distance/correlation.py`
- `explore/fastmap_distance/dataset.py`
- `explore/fastmap_distance/decoder_calibration.py`
- `explore/fastmap_distance/decoder_pilot.py`
- `explore/fastmap_distance/decoder_pilot_report.py`
- `explore/fastmap_distance/descriptor_study.py`
- `explore/fastmap_distance/descriptor_suite.py`
- `explore/fastmap_distance/dimension_optimization.py`
- `explore/fastmap_distance/dimension_optimization_report.py`
- `explore/fastmap_distance/dimension_study.py`
- `explore/fastmap_distance/distance_dimension_report.py`
- `explore/fastmap_distance/fixed_evaluation_run.py`
- `explore/fastmap_distance/generate.py`
- `explore/fastmap_distance/gradient_moves.py`
- `explore/fastmap_distance/gradient_pilot.py`
- `explore/fastmap_distance/gradient_pilot_report.py`
- `explore/fastmap_distance/long_algorithm_sweep.py`
- `explore/fastmap_distance/matrix_spectrum_correlations.ipynb`
- `explore/fastmap_distance/plot_descriptor_runs.py`
- `explore/fastmap_distance/plot_fixed_evaluation_runs.py`
- `explore/fastmap_distance/profile_susceptibility.py`
- `explore/fastmap_distance/profile_timing.py`
- `explore/fastmap_distance/resume_decoder_pilot.py`
- `explore/fastmap_distance/single_algorithm_run.py`
- `explore/fastmap_distance/validate.py`
- `explore/single_electron_displacements.py`
- `study/legacy_notebooks/explore.ipynb`
- `study/legacy_notebooks/fastmap_dimension_study.ipynb`
- `inverse.py`
- `plots.ipynb`
- `problems/__init__.py`
- `problems/base.py`
- `problems/plasmon/__init__.py`
- `problems/plasmon/descriptors.py`
- `problems/plasmon/forward.py`
- `problems/plasmon/objectives.py`
- `problems/plasmon/paired_response.py`
- `problems/plasmon/problem.py`
- `runs/README.md`
- `runs/__init__.py`
- `runs/algorithm_100_best.json`
- `runs/algorithm_100_best_paired.json`
- `runs/algorithm_100_best_paired_plan.json`
- `runs/algorithm_100_best_plan.json`
- `runs/algorithm_sweep.json`
- `runs/algorithm_sweep_100.json`
- `runs/algorithm_sweep_100_base.json`
- `runs/algorithm_sweep_base.json`
- `runs/bare_transitions_d16_1000.json`
- `runs/bare_transitions_d16_starts8_round64_1000.json`
- `runs/descriptor_suite.json`
- `runs/descriptor_suite_full.json`
- `runs/descriptor_suite_peaks.json`
- `runs/distance_dataset.json`
- `runs/distance_dimension_comparison.json`
- `runs/electron_count_visualisation.json`
- `runs/embedding_decoder_pilot.json`
- `runs/embedding_dimension_comparison.json`
- `runs/fastmap_best_freq5.json`
- `runs/fastmap_best_freq5_plan.json`
- `runs/fastmap_dimensions.json`
- `runs/fastmap_downsampled.json`
- `runs/fastmap_downsampled_retained_256.json`
- `runs/fastmap_downsampled_smoke.json`
- `runs/fastmap_extended_downsampled.json`
- `runs/fastmap_extended_susceptibility.json`
- `runs/fastmap_freq5_starts10.json`
- `runs/fastmap_freq5_starts10_halfswap.json`
- `runs/fastmap_freq5_starts10_halfswap_plan.json`
- `runs/fastmap_freq5_starts10_halfswap_pool1024.json`
- `runs/fastmap_freq5_starts10_halfswap_pool1024_plan.json`
- `runs/fastmap_freq5_starts10_halfswap_pool4096.json`
- `runs/fastmap_freq5_starts10_halfswap_pool4096_2000.json`
- `runs/fastmap_freq5_starts10_halfswap_pool4096_2000_plan.json`
- `runs/fastmap_freq5_starts10_halfswap_pool4096_plan.json`
- `runs/fastmap_freq5_starts10_plan.json`
- `runs/fastmap_freq5_starts4_halfswap_pool4096.json`
- `runs/fastmap_freq5_starts4_halfswap_pool4096_plan.json`
- `runs/fastmap_grid.json`
- `runs/fastmap_grid_100.json`
- `runs/forward_gaussians.json`
- `runs/forward_triangle.json`
- `runs/forward_uniform.json`
- `runs/gradient_pilot.json`
- `runs/single_electron_displacements.json`
- `runs/staged_reconstruction.json`
- `solvers/__init__.py`
- `solvers/base.py`
- `solvers/random_search.py`
- `solvers/staged_reconstruction.py`
- `tests/test_algorithm_sweep.py`
- `tests/test_decoder_pilot.py`
- `tests/test_legacy_child_phase.py`
- `tests/test_long_algorithm_sweep.py`
- `tests/test_run_io.py`
