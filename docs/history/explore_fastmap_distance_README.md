# FastMap distance exploration

The [embedding-space mutation pilot](EMBEDDING_DECODER.md) uses a differentiable
bare-transition calculation to decode proposed FastMap points into legal grid
layouts. It compares the paper's reference-distance decoder, a direct fitted-
projection decoder, and the existing mixed mutation policy.
The [completed results](EMBEDDING_DECODER_RESULTS.md) include all 18 trials,
decoding fidelity, grid-repair effects, timings, paired plots and full audits.

The [paired distance/dimension comparison](DISTANCE_DIMENSION_COMPARISON.md)
gives susceptibility Frobenius and bare-transition Wasserstein-1 the same targets,
initial pools, seeds, dimensions, mutation settings and wall-time budgets.
The [completed48-trial results](DISTANCE_DIMENSION_RESULTS.md) include paired
comparisons, fixed-count checks, actual embedding diagnostics and every run plot.

The [dimension study](DIMENSION_RESULTS.md) measures how much susceptibility
distance FastMap preserves as its dimension count increases, with elbow plots,
held-out reconstruction, a PCA reference and mutation-pool diagnostics.
The [controlled optimization comparison](DIMENSION_OPTIMIZATION.md) tests whether
higher dimension counts improve the search while keeping mutation and the true
peak objective fixed. The [completed results](DIMENSION_OPTIMIZATION_RESULTS.md)
include all 24 trials, paired comparisons and every run plot.

The [RPA descriptor study](DESCRIPTORS.md) adds Casida, compressed Casida,
f-sum, bare-transition, and Coulomb-eigenvalue Wasserstein distances, with a
bounded reproducible benchmark, timing logs, checkpoints, and result reports.
The [executed pilot results](DESCRIPTOR_RESULTS.md) include the measured
accuracy/runtime trade-off, numerical failures, and fine-grid verification.
The [peak-objective rerun](PEAK_RESULTS.md) optimizes peak assignment and logs
the original spectrum MSE only for analysis; [objective details](PEAK_OBJECTIVE.md)
describe scoring, diagnostics, configuration and recovery.
The [algorithm sweep](ALGORITHM_SWEEP.md) holds susceptibility distance and peak
loss fixed while comparing search/embedding/sampling configurations, followed
by confirmation on fresh seeds. It preserves all MSE diagnostics and timing logs.
The [algorithm results](ALGORITHM_RESULTS.md) compare the paired seeds and link
the plots, exact configs, timing records and artifact audits.
The [100-electron repeat](ALGORITHM_100.md) uses the same 42-run design with a
frozen runtime, bounded spectrum memory, and durable stop/resume support.
That sweep was stopped at the user's request. Its replacement,
[one run using the 10-electron winner](ALGORITHM_100_SINGLE.md) and the
[paired-response forward backend](ALGORITHM_100_PAIRED.md), is also paused
at the user's request.

The [gradient-ranked move pilot](GRADIENT_PILOT.md) compares ordinary FastMap
with random and gradient-ranked legal grid hops at equal wall time, on 10 and
20 electrons. The differentiable proxy ranks proposals; only the true peak
objective selects incumbents. All full spectra, passive MSE diagnostics,
gradients, proposals and timings are archived.
The [pilot results](GRADIENT_RESULTS.md) contain all 18 completed trials, paired
comparisons, proxy-alignment diagnostics and links to every plot.

This directory contains the generation code, settings, reader, and generated
data for studying which inexpensive distances track differences in plasmon
spectra. The [correlation notebook](matrix_spectrum_correlations.ipynb) analyzes
the common dataset; FastMap solver integration is a subsequent experiment.

## Matrix/spectrum correlation notebook

Open `matrix_spectrum_correlations.ipynb` with the `torch` Python environment
and run all cells. Dependencies are declared in the project's `analysis` extra;
if needed, install them in your chosen environment with `pip install -e '.[analysis]'`
from the repository root. The notebook works when opened from this directory or
the repository root.

It compares V, H, combined susceptibility, and susceptibility at each frequency
against the full spectrum using train-only PCA followed by linear CCA. It also
includes scalar Pearson/Spearman diagnostics, training/held-out score plots, and
shuffled-spectrum controls. Complex susceptibility retains real and imaginary
parts. Particle labels are sorted lexicographically by coordinates before
matrix features are formed. Hyperparameters and the fixed configuration split
are exposed near the top.

An executed copy includes tables and plots. Rerunning exports CSV tables, PNG
figures, and split/provenance metadata into `analysis/` (Git-ignored). These are
linear associations in the retained PCA subspaces, not proof that a cheap
matrix distance preserves spectral similarity. See the interpretation cell
before using these results to choose a FastMap distance.

## Timing susceptibility and the forward pass

For timing the current 100-point grid problem, run from the repository root:

```bash
# One complete forward calculation with function-level/per-frequency timings:
conda run -n torch python -m explore.fastmap_distance.profile_timing --log time_analysis.log
# Susceptibility only: fixed eigensystem, warm-up, repeated shuffled frequencies:
conda run -n torch python -m explore.fastmap_distance.profile_susceptibility --repeats 10 --log time_analysis.log
```

Both append to the log. The susceptibility benchmark exports raw timing samples,
a per-frequency CSV, a summary, and `analysis/susceptibility_timing.png`. Its
single-frequency numbers measure calls inside sweeps, excluding shared
Hamiltonian/eigensystem setup and process startup. They are not independent
single-frequency process-launch timings.

## First dataset

- 1,000 independently sampled configurations, with a reproducible master seed.
- 10 occupied sites per configuration on a 21 x 21 grid in `[0,1] x [0,1]`.
- Cell size `0.05`; grid origin zero; boundary intersections included; no
  periodic wrapping. A site can contain only one particle.
- Each configuration chooses sites uniformly without replacement. Labels are
  in sampled site order; no physical particle correspondence is implied between
  configurations.
- The same 100 frequencies from 0.1 to 5.0 and the same physical parameters
  are used for every configuration. All settings are in [runs/distance_dataset.json](../../runs/distance_dataset.json).
- Approximately 163 MB of numeric arrays before compression, excluding archive
  headers and metadata. Actual compressed size is recorded by the audit.

From the repository root, generate or inspect the dataset with:

```bash
conda run -n torch python -m explore.fastmap_distance.generate --dry-run
conda run -n torch python -u -m explore.fastmap_distance.generate
```

The default config is `runs/distance_dataset.json`; pass another file as the
first argument to generate a different dataset.

The default output is `explore/fastmap_distance/data/grid_10_points_1000/`.
To generate only a pilot and then continue that same dataset:

```bash
conda run -n torch python -u -m explore.fastmap_distance.generate --limit 5
conda run -n torch python -u -m explore.fastmap_distance.generate --resume
```

Do not run the two fresh-generation examples against the same output directory.
Existing data is never overwritten; use `--resume` or a new `--output` directory.
Resume rejects changed settings, generator/model source code, or numerical
library versions. Each configuration has its own deterministic seed, so a
resumed run produces the same arrays as an uninterrupted run. One process should
write a dataset directory at a time.

## Stored arrays

Each `config_000000.npz`, `config_000001.npz`, etc. is a compressed NumPy archive:

| Key | Shape for this dataset | Type | Meaning |
| --- | --- | --- | --- |
| `positions` | `(2, 10)` | float64 | Coordinates; particles are columns |
| `frequencies` | `(100,)` | float64 | Frequency order used by all response arrays |
| `spectrum` | `(100,)` | float64 | FirstEELS at each frequency |
| `V` | `(10, 10)` | float64 | Coulomb matrix, stored once per configuration |
| `H` | `(10, 10)` | float64 | Hamiltonian, stored once per configuration |
| `susceptibility` | `(100, 10, 10)` | complex128 | Complete bare susceptibility matrix `chi_0` at every frequency |
| `config_id`, `seed` | scalar | integer | Stable configuration ID and sampling seed |
| `dataset_fingerprint` | scalar | string | Identifies settings and implementation |

`manifest.json` stores the full problem, sampling policy, grid size, precision,
axis conventions, source hash, library versions, per-file checksums, generation
times, failures, and completion status. Files and manifest updates are committed
with atomic renames. A numerical failure stops generation and records its ID;
the generator does not silently replace that geometry and bias the dataset.

Read one configuration without loading the entire dataset:

```python
from explore.fastmap_distance.dataset import ConfigurationDataset

dataset = ConfigurationDataset("explore/fastmap_distance/data/grid_10_points_1000")
sample = dataset[0]
positions = sample["positions"]
V = sample["V"]
H = sample["H"]
chi_at_frequency_7 = sample["susceptibility"][7]
spectrum = sample["spectrum"]
```

Archives use native complex arrays; imaginary parts are retained. Loading uses
`allow_pickle=False`. `V` and `H` do not depend on frequency in this model.
The dielectric matrix can be reconstructed as `I - V @ chi` for each frequency.

Audit all saved files, and independently recompute selected configurations:

```bash
conda run -n torch python -m explore.fastmap_distance.validate \
  explore/fastmap_distance/data/grid_10_points_1000 \
  --recompute 3 \
  --output explore/fastmap_distance/data/grid_10_points_1000/validation.json
```

The audit checks checksums, finite values, array precision/shapes, grid occupancy,
bounds, matrix symmetry/diagonals, occupancy-set uniqueness, and selected forward
recomputations. Generated arrays and their manifest are excluded from Git.

## Interpretation for the later distance study

Raw coordinate and matrix differences depend on particle labeling. Comparing
`V`, `H`, or `chi` element by element without handling permutations may measure
label choices rather than physical differences. Keep this distinction explicit
when comparing descriptors and distance functions.

This is a grid of **sampled frequencies**, not a continuous spectrum. The
frequency spacing is approximately 0.0495 while `gamma=0.01`; narrow peaks may
fall between samples. A distance that correlates on these stored samples still
needs validation on a finer frequency grid. Also, pairwise distances from the
same 1,000 configurations are dependent observations; later train/test splits
should separate configurations rather than only split pairs.
