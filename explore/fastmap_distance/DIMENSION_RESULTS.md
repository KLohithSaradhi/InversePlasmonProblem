# FastMap dimensions and distance preservation

The current distance is `||chi_A(0.1) - chi_B(0.1)||_F`, using the complex
susceptibility matrix with rows and columns ordered by sorted occupied grid
sites. The recent optimizer configurations use three FastMap dimensions,
ten pivot iterations, threshold zero and a 32-candidate pool. This distance
is separate from the true peak objective.

The dimension study ran on 28 November 2026. It computed single-frequency
signatures and reused prior layout records; it ran no full spectra or new
optimization trials. The numerical analysis and primary plots took 19.03 seconds.
The optimizer, objective, mutation probabilities and paused 100-electron runs
were not changed.

## Elbow metrics

For a fixed set of pairs, let `d` be the original susceptibility distance and
`dhat(k)` the Euclidean distance between k-dimensional FastMap coordinates.

- **Squared-distance energy retained:** `sum(dhat(k)**2) / sum(d**2)`.
- **Normalized stress:** `sqrt(sum((d-dhat(k))**2) / sum(d**2))`; zero is exact.
- **Nearest-neighbor recall@8:** overlap between the eight original nearest
  neighbors and the eight embedding neighbors, divided by eight.

The energy fraction measures squared-distance preservation; it does not say
that every distance has that relative accuracy or measure peak information.
No coordinate rescaling or clipping was applied. Every dimension uses a prefix
of the same seeded fit, ensuring that earlier pivots remain identical.

## Results on optimizer-like mutation pools

Five pools per electron count each retained the three final ordinary-FastMap
incumbents from the preceding pilot and generated 29 children using the existing
50% local / 30% relocation / 20% restart mixture. Each pool was refitted with
five pivot seeds. These are controlled sampled pools, not historical pool
reconstructions; retained parents are shared across repeats. Bands in the plots
are observed ranges across the 25 fits, rather than confidence intervals.

| Electrons | Energy at k=3 | Neighbor recall at k=3 | Dimensions for 90% energy | Dimensions for 95% energy |
|---:|---:|---:|---:|---:|
| 10 | 45.7% | 66.5% | 12 | 14 |
| 20 | 46.8% | 69.3% | 14 | 17 |

At k=12, the ten-electron pools retained 91.6% energy and 93.2% of neighbors.
At k=14, the twenty-electron pools retained 90.4% energy and 93.0% of neighbors.
Thus three dimensions introduce substantial distance distortion on these pools.
A controlled optimization comparison at k=3,8,12,16 would test whether reducing
that distortion improves search, while keeping mutation fixed.

The broader uniform and previously visited populations require more dimensions.
For ten electrons, held-out 90% energy thresholds were 35 and 34 respectively.
For twenty electrons, neither population reached 90% with 64 dimensions.
These populations each used 256 training and 128 held-out layouts. Held-out
coordinates were projected using the fitted FastMap pivots. PCA fitted on the
same training features supplies a Euclidean subspace reference.

## Mutation ordering diagnostic

A local move can change sorted particle order. Keeping the moved electron's
identity gives a different row/column alignment for comparison. Among the
sampled local hops, 9/63 at ten electrons and 18/68 at twenty electrons changed
that ordering. For those reordered hops, the median canonical-distance to
particle-aligned-distance ratios were 1.63 and 2.63; maxima were 5.28 and 18.04.
These are diagnostic comparisons under a known single-electron correspondence,
not a validated replacement distance. More embedding dimensions preserve the
current canonical-distance jumps more faithfully; alignment needs a separate
comparison.

## Artifacts and checks

[Notebook with executed plots](../../fastmap_dimension_study.ipynb) ·
[Compact elbow plot](../../outputs/fastmap_dimensions_20261128/mutation_pool_elbow.png) ·
[Full report](../../outputs/fastmap_dimensions_20261128/REPORT.md) ·
[Input plan](../../runs/fastmap_dimensions.json) · [Implementation](dimension_study.py).

[All per-fit metrics](../../outputs/fastmap_dimensions_20261128/curves.csv) ·
[Thresholds](../../outputs/fastmap_dimensions_20261128/dimension_thresholds.csv) ·
[Ordering diagnostic](../../outputs/fastmap_dimensions_20261128/single_move_ordering.csv) ·
[Timings](../../outputs/fastmap_dimensions_20261128/timings.json) ·
[Independent artifact audit](../../outputs/fastmap_dimensions_20261128/artifact_audit.json).

Five focused unit tests passed. The end-to-end smoke completed. An independent
saved-data audit checked all 6,792 metric rows from 84 embeddings over 14 datasets,
including complex Frobenius equivalence, neighbor recall, held-out projection
checks and the PCA training-energy bound. The notebook code cells were executed
in the Torch environment. All layouts, signatures, original distances, embeddings,
pivots, source hashes and timings are archived under the output directory.

Background: [Faloutsos and Lin, FastMap (1995)](https://doi.org/10.1145/223784.223812).
