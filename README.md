# Inverse Plasmon Design

**Given an electron energy-loss spectrum, can we find an electron layout that produces it?**

This project searches discrete electron configurations using FastMap-guided
black-box optimization. A forward model maps positions to a FirstEELS spectrum;
the inverse task searches for a layout whose spectral peaks match a target.

## Course project and goal

This repository is the **CSCI 596: Scientific Computing and Visualization**
final project under the **Programming** option. It combines numerical linear
algebra, scientific computing, black-box optimization, dimensionality reduction
and visualization in an inverse-design problem.

The main goal is to determine whether a computational search can recover a
discrete electron layout whose FirstEELS spectrum reproduces the important peaks
of a given target spectrum. Because multiple layouts can produce the same or
nearly the same response, success means finding a **spectrally equivalent**
layout—not necessarily recovering the target coordinates.

### Specific objectives

1. Implement and validate the forward map from electron coordinates to a
   frequency-dependent FirstEELS spectrum.
2. Formulate the inverse problem as a finite search over collision-free electron
   layouts on a bounded grid.
3. Reduce expensive forward evaluations by using inexpensive spectral
   descriptors and FastMap-guided candidate selection.
4. Measure reconstruction quality using peak assignment loss, strict peak
   recall and full-spectrum error.
5. Visualize the target and achieved layouts, their spectra and optimization
   progress, while retaining enough configuration and provenance to reproduce
   each reported result.

### Expected outcome

The working hypothesis is that the search can align the dominant target peak
locations and approximate their shapes within a fixed evaluation budget, even
when the recovered layout differs from the target. The experiments below test
that hypothesis and also expose its limits: exact amplitudes are difficult to
match, performance varies across targets and the inverse map is non-unique.

## Quick start

Python **3.10 or newer** on Linux or WSL is recommended. From the repository
root, install the dependencies and run the small end-to-end validation example:

```bash
python -m pip install -r requirements.txt
python main.py validate configs/smoke_fastmap.json
python main.py optimize configs/smoke_fastmap.json --output outputs/demo
python main.py plot outputs/demo
```

The smoke configuration uses three electrons and only eight unique objective
evaluations. It verifies the workflow; it is not an optimization benchmark.
See the [usage guide](docs/USAGE.md) for forward calculations, full experiments,
resume behavior, studies and output files.

## From electron positions to a spectrum

The example below places **10 electrons** in a unit square on a grid with spacing
**0.05**. Each grid site can hold one electron. The spectrum on the right is the
forward response of the layout on the left.

![Ten electron positions and their corresponding forward spectrum](docs/figures/positions_and_spectrum.png)

## How large is the search space?

Including both boundaries, this grid has **21 × 21 = 441 sites**. For **N**
indistinguishable electrons occupying distinct sites, the number of layouts is

```math
\Omega(N) = \binom{441}{N} = \frac{441!}{N!\,(441-N)!}
```

| Electrons | Possible layouts on the same grid |
| ---: | ---: |
| **10** | **69,180,774,489,220,679,208** ≈ 6.918 × 10<sup>19</sup> |
| 20 | 2.055 × 10<sup>34</sup> |
| 30 | 2.960 × 10<sup>46</sup> |

More generally, for a rectangular box with side lengths **Lₓ**, **Lᵧ** and grid
spacing **h**:

```math
M = \left(\left\lfloor\frac{L_x}{h}\right\rfloor + 1\right) \left(\left\lfloor\frac{L_y}{h}\right\rfloor + 1\right), \qquad \Omega(N) = \binom{M}{N}
```

These counts treat rotated layouts as distinct site sets; permuting electron
labels does not create a new layout.

## Why the inverse problem is not unique

Rotate the example by **90°, 180° or 270°** about the center of the square.
The occupied sites change, while all pairwise distances remain the same.
In this model, the interaction matrices depend on those distances, so the
corresponding spectra overlap to numerical precision.

![Original and rotated electron layouts with overlapping spectra](docs/figures/rotation_nonuniqueness.png)

**A spectrum cannot determine a unique orientation.** Without fixing orientation,
the inverse problem fails the uniqueness condition for a well-posed problem.
These examples are equivalent under rigid rotation; they demonstrate non-uniqueness
in laboratory coordinates, rather than different internal geometries.

## Different geometries with nearly identical spectra

A stronger visual example uses the same 10-electron target and a second layout
with **different internal geometry**. Their raw spectra nearly overlap across
**0.1–5.0**, with the same physical parameters and broadening of **0.01**.

![Two different electron geometries with visually overlapping spectra](docs/figures/different_geometries_spectrum.png)

| Independent check on 16,001 frequencies | Result |
| --- | ---: |
| Relative spectral L2 error | **0.0744%** |
| Largest pointwise difference / target's tallest peak | **0.138%** |
| Target peaks matched within 0.02 | **5 of 5** |
| RMSE between sorted pair-distance lists | **0.03982 model units** |

The different pair-distance lists prove that these layouts cannot be related by
translation, rotation, reflection or electron relabeling. Both remain inside the
same unit square.

This example uses **continuous positions**. It was obtained in a separate direct
spectrum-fitting study, initialized from the saved FastMap result; the existing
lattice FastMap run retains its peak-only objective. The close match is
**approximate and band-limited**: the spectra differ when the comparison window
is extended to 0.1–30. This illustrates the ambiguity of recovering a geometry
from a limited spectral window, rather than proving exact all-frequency equality.

[Coordinates, spectra and physical settings](study/examples/spectral_twins/) ·
[Fit method and independent checks](study/examples/spectral_twins/metrics.json)

The optimization goal is therefore a **spectrally matching layout**. Recovering
the exact original coordinates is not required for a successful spectral match.

## Searching with FastMap

1. **Describe candidates cheaply.** Bare-transition signatures summarize
   single-particle transition energy gaps. A normalized Wasserstein-1 distance
   compares these distributions without a full frequency sweep.
2. **Embed the candidate pool.** FastMap represents candidate distances in a
   lower-dimensional space used to guide search.
3. **Create legal children.** Mix local moves, multi-electron relocations,
   independent restarts and centered half swaps within a parent layout.
4. **Evaluate promising layouts.** Compute their true spectra with the paired
   forward backend and score them against the target.
5. **Select by peaks.** Minimize peak assignment loss, including frequency,
   height and width errors plus unmatched-peak penalties. Full-spectrum MSE is
   logged for analysis and has **zero weight** in this run's selection objective.

## A saved inverse-design result

The figure below comes from a completed **10-electron, 1,000-evaluation run**.
Orange denotes the target and best-so-far loss; blue denotes the achieved result
and individually evaluated losses.

![Target and achieved layouts, target and achieved spectra, and loss versus unique evaluations](docs/figures/inverse_design_result.png)

| Run setting | Value |
| --- | --- |
| Distance / FastMap dimensions | Uniform bare-transition W1 / **8** |
| Candidate pool / search starts | **1,024 / 10** |
| Evaluations per round / total | **40 / 1,000** |
| Frequency window / samples | **0.1–5.0 / 1,001** |
| Broadening / random seed | **0.01 / 44** |

| Observed result | Value |
| --- | ---: |
| Initial → final best peak loss | **0.699675 → 0.057648** |
| Target peaks matched within 0.02 | **4 of 5 (80%)** |
| Evaluation at which the best layout was found | **322** |
| Full-spectrum MSE, analysis only | **0.503186** |

This is one selected illustrative run, not an average across seeds. The spectra
still differ in peak heights and one target peak misses the frequency tolerance.
A separate 4,001-frequency check retained **4/5** matched target peaks and measured
peak loss **0.056269**. It was performed after optimization and did not select
the winning layout.

The loss curve uses **unique objective evaluations** on the horizontal axis.
Repeated cached layouts do not consume this budget. Target generation and final
verification are outside the search count.

[Saved example and exact config](study/examples/readme_run/) ·
[Run metrics and original source references](study/examples/readme_run/metrics.json) ·
[Rotation and figure validation](docs/figures/validation.json)

<!-- APPROVED_TARGET_RUNS_START -->

## Results across five approved targets

These are the five reviewed 10-electron targets with at least three peaks. Each run uses bare-transition W1, 8 FastMap dimensions, a 4,096-candidate pool, 10 starts, 40 evaluations per round and a 2,000-evaluation budget (seed 43). The grid spacing is 0.05; spectra cover 0.1–5.0 with 1,001 samples and broadening 0.01.

Peak assignment loss selects each achieved layout. Full-spectrum MSE and strict peak recall are recorded for analysis. Curves use unique evaluations.

| Target | Status | Evaluations | Peak loss | Target peaks matched within 0.02 |
| --- | --- | ---: | ---: | ---: |
| 3 | Complete | 2,000 | 0.121660 | 1/5 |
| 4 | Complete | 2,000 | 0.277883 | 0/4 |
| 5 | Complete | 2,000 | 0.141474 | 0/4 |
| 6 | Interrupted | — | — | — |
| 7 | Stopped | — | — | — |

Each figure shows the target and achieved positions, their spectra, and peak loss versus evaluations. The table reports strict peak recall separately because a lower assignment loss does not necessarily mean more peaks lie inside the 0.02 frequency tolerance.

### Target 3

![Target 3: target and achieved layouts, spectra and loss curve](docs/figures/approved_target_003.png)

[Saved data and settings](study/examples/approved_targets/target_003/) · [Metrics](study/examples/approved_targets/target_003/metrics.json)


[Regenerate these figures](study/notebooks/publish_approved_runs.ipynb)

<!-- APPROVED_TARGET_RUNS_END -->

## Current conclusions and limitations

- **The proof of concept works, but not uniformly.** The selected 1,000-evaluation
  example matched four of five target peaks within a frequency tolerance of 0.02,
  while the broader approved-target runs were less consistent.
- **A good spectrum does not imply the original geometry.** Rotations preserve
  the response, and the continuous-position example shows that genuinely
  different internal geometries can also be nearly indistinguishable over a
  limited frequency band.
- **The discrete model restricts the answer.** Candidate coordinates lie on a
  bounded grid, so grid spacing trades search-space size against geometric
  resolution.
- **The selection metric emphasizes peaks.** Peak frequency, height and width
  guide the reported FastMap run. Full-spectrum MSE is diagnostic and does not
  select candidates, so improvements in the objective need not improve every
  point of the spectrum.
- **The physics uses model units.** The current Hamiltonian and Coulomb formulas
  omit calibration factors needed for direct SI-unit predictions. The reported
  results should be interpreted as a computational inverse-design study.
- **The evidence is not yet a statistical benchmark.** The highlighted run is a
  reproducible example, not an average over many seeds. More targets, repeated
  seeds and matched-budget baselines are needed before making general performance
  claims.

## What's Next

1. **Compare with ML surrogates.** Benchmark the current search against machine-learning surrogate models under matched evaluation budgets.
2. **Make the search more stable and adaptable.** The current search is still finicky. Add more intelligent exploration and candidate selection so it responds better to different target spectra and produces more consistent results.

## Reproduce the presentation

Run from the repository root in a Python 3.10+ Linux/WSL environment:

```bash
python -m pip install -r requirements.txt
python -m study.presentation
python -m study.spectral_twins --plot-example study/examples/spectral_twins --output docs/figures
```

This regenerates the figures from the compact saved example and verifies the
spectra and rotations through the shared forward backend. It does not launch
optimization. PNG and SVG versions are saved under `docs/figures/`.

To launch a new optimization with the illustrated settings:

```bash
python main.py optimize study/examples/readme_run/config.json --output outputs/readme_run
python main.py plot outputs/readme_run
```

## Repository guide

| Location | Purpose |
| --- | --- |
| `main.py`, `execution.py` | Shared entry point and experiment runner |
| `forward.py`, `problem.py`, `problems/plasmon/` | Physics, paired response and layout constraints |
| `fastmap.py`, `optimizer.py`, `mutations.py` | Embedding, search and candidate creation |
| `objectives.py`, `distances.py`, `descriptors.py` | Peak scoring and distance representations |
| `configs/` | Optimization inputs |
| `study/` | Study scripts, study configs, notebooks and the saved example |
| `tests/` | Numerical and execution checks |

[Usage and recovery](docs/USAGE.md) · [Configuration reference](docs/CONFIGURATION.md) ·
[FastMap source provenance](docs/FASTMAP_PROVENANCE.md)
