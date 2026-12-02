# Paired distance and FastMap dimension comparison: results

Completed all 48 fresh trials. Search-suite wall time was 49.16 minutes. Every selected score passed independent verification. The original 100-electron runs remain stopped.

Both distances were rerun together at 3,8,12,16 FastMap dimensions, on the same fixed 10/20-electron targets with seeds 42, 43, 44. Every N/seed shared its initial 32-candidate pool across all eight arms. Only distance kind and dimension count varied; the existing mutation mechanisms and 50% local / 30% relocation / 20% restart mixture, search settings, physics and true peak objective were held fixed.

Each trial received 180 seconds of search wall time on one physical core, with one Torch/BLAS thread. A seed block ran all 16 configurations serially on the same core in randomized order; three blocks ran concurrently. Scores use the paired backend, gamma 0.01 and 6,001 frequencies. Late scores were logged and excluded. Independent final verification and diagnostic serialization were outside search.

Susceptibility uses the complex matrix Frobenius norm at frequency 0.1. Bare transitions use uniform unit-mass Wasserstein-1 between transition energies eligible under the actual Fermi occupations; this is the unchanged descriptor implementation from the earlier benchmark.

Only true peak loss selected incumbents. Strict recall within 0.02 is reported at that incumbent; original full-spectrum MSE remains analysis-only. Best encountered recall is a retrospective diagnostic and does not choose the result. Earlier baseline trials were not substituted.

## Interpretation

**Bare transitions remain a useful candidate, especially around eight requested
dimensions, but there is no universal winner.** At 8D, mean strict recall was
15.9% versus 11.1% for susceptibility at 10 electrons, and 9.6% versus 7.4% at 20
electrons. The paired recall wins/ties/losses were 2/0/1 at each size. At 10
electrons, susceptibility had lower mean scalar peak loss at every tested
dimension. At 20 electrons, bare transitions improved both mean recall and loss
relative to susceptibility at 12D and 16D, while susceptibility at 3D retained the
lowest overall mean peak loss.

After choosing dimension within this same sweep, the best mean strict recall
was tied between distance families: 15.9% at 10 electrons (bare 8D and
susceptibility 16D) and 9.6% at 20 electrons (bare 8D/12D and susceptibility 3D).
Susceptibility's tied configurations had lower scalar peak loss. These are
exploratory observations on one target per size and three seeds, with substantial
seed variation; selecting the best of four dimensions is not fresh-seed
confirmation.

**The actual embedding diagnostics reveal a compatibility limitation.** For the
matched initial pools, increasing dimensions consistently reduced susceptibility
distance stress. For bare-transition Wasserstein-1, stress increased beyond the
low-dimensional fits and initial-pool neighbor preservation fell at 12D/16D.
Requested 16D also produced only about 12 active coordinates on average. These are
measurements of the existing Euclidean-residual FastMap implementation, not a
general verdict on Wasserstein descriptors. Keep 3D/8D bare-transition arms in
future comparisons rather than assuming extra dimensions improve their fidelity.

The cost difference is small at these sizes. Mean signature-plus-distance-call
cost was 0.28 seconds for susceptibility and 1.12 seconds for bare transitions per
180-second trial; full forward/scoring work dominated. These totals exclude other
embedding arithmetic, which is retained in the search-time residual.

The secondary 128-evaluation check gives bare transitions higher mean strict
recall at all four dimensions on the 20-electron target. No paired seed loses
recall there at that prefix, although comparisons across dimensions reuse the
same three seeds and are not independent evidence. On the 10-electron target,
susceptibility is better or tied on mean recall at 128 evaluations. This
prefix analysis is secondary and does not replace the primary fixed-time result.

Fresh fixed-time susceptibility controls can have different final recalls from
the preceding dimension-only sweep. All 24 controls were checked against that
sweep: every shared query and peak loss matched. The changed endpoints come
from different numbers of completed evaluations; a later lower-loss incumbent
can have either higher or lower strict recall. There was no mutation or physics
change hidden in the repeated controls.

## Matched results by dimension

| Electrons | Dimensions | Susceptibility recall | Bare recall | Susceptibility peak loss | Bare peak loss |
|---:|---:|---:|---:|---:|---:|
|10|3|11.1%|6.3%|0.061727|0.063956|
|10|8|11.1%|15.9%|0.052240|0.065282|
|10|12|12.7%|7.9%|0.053437|0.055281|
|10|16|15.9%|12.7%|0.056748|0.059063|
|20|3|9.6%|8.9%|0.116453|0.123170|
|20|8|7.4%|9.6%|0.117575|0.120015|
|20|12|3.0%|9.6%|0.130478|0.123094|
|20|16|4.4%|7.4%|0.132812|0.121415|

## Paired distance differences

| Electrons | Dimensions | Bare recall wins / ties / losses | Mean recall difference | Mean peak-loss difference |
|---:|---:|---:|---:|---:|
|10|3|1 / 0 / 2|-4.76 percentage points|+0.002230|
|10|8|2 / 0 / 1|+4.76 percentage points|+0.013043|
|10|12|0 / 1 / 2|-4.76 percentage points|+0.001843|
|10|16|1 / 0 / 2|-3.17 percentage points|+0.002314|
|20|3|0 / 2 / 1|-0.74 percentage points|+0.006717|
|20|8|2 / 0 / 1|+2.22 percentage points|+0.002441|
|20|12|2 / 0 / 1|+6.67 percentage points|-0.007385|
|20|16|1 / 0 / 2|+2.96 percentage points|-0.011397|

## Best observed configurations within this sweep

- N=10: highest mean strict recall was 15.9% with Susceptibility Frobenius at 16D. Lowest mean peak loss was 0.052240 with Susceptibility Frobenius at 8D.
- N=20: highest mean strict recall was 9.6% with Susceptibility Frobenius at 3D. Lowest mean peak loss was 0.116453 with Susceptibility Frobenius at 3D.

These are the best observed combinations on one target per electron count and three seeds. Choosing among four dimension settings uses the same seed set, so it is not a held-out confirmation. Paired fixed-dimension comparisons and individual seed traces remain the main evidence. Strict recall and scalar peak loss can favor different settings.

## Cost and representation diagnostics

Timing logs separate full forward/scoring, signature construction, raw distance callbacks and other search work. Other work includes embedding arithmetic, mutation, initialization, fitted-pool snapshots and ordinary logging. Per-round snapshots were serialized inside the search budget for both arms.

| Electrons | Distance | Dimensions | Mean full evaluations | Mean signature seconds | Mean distance-callback seconds | Mean active coordinates |
|---:|---|---:|---:|---:|---:|---:|
|10|Susceptibility Frobenius|3|295.3|0.209|0.034|3.00|
|10|Susceptibility Frobenius|8|300.3|0.207|0.091|8.00|
|10|Susceptibility Frobenius|12|291.3|0.204|0.135|12.00|
|10|Susceptibility Frobenius|16|303.3|0.212|0.197|16.00|
|10|Bare-transition Wasserstein-1|3|310.3|0.200|0.337|3.00|
|10|Bare-transition Wasserstein-1|8|297.3|0.198|0.855|7.79|
|10|Bare-transition Wasserstein-1|12|305.3|0.205|1.266|10.55|
|10|Bare-transition Wasserstein-1|16|310.7|0.209|1.614|11.87|
|20|Susceptibility Frobenius|3|172.0|0.162|0.025|3.00|
|20|Susceptibility Frobenius|8|173.0|0.161|0.066|8.00|
|20|Susceptibility Frobenius|12|177.0|0.161|0.104|12.00|
|20|Susceptibility Frobenius|16|168.0|0.156|0.132|16.00|
|20|Bare-transition Wasserstein-1|3|174.0|0.143|0.305|3.00|
|20|Bare-transition Wasserstein-1|8|175.7|0.148|0.804|7.83|
|20|Bare-transition Wasserstein-1|12|169.0|0.137|1.057|10.15|
|20|Bare-transition Wasserstein-1|16|168.3|0.142|1.376|12.16|

Requested dimensions can exceed the number of active coordinates when the existing FastMap residual construction zeroes axes. This matters especially for the non-Euclidean Wasserstein distance. Saved coordinates support normalized distance stress and neighbor recall; no Euclidean squared-distance-energy interpretation or coordinate rescaling is imposed. Initial pools are matched, while populations of later fitted pools diverge with the optimization. All preservation diagnostics describe fidelity to the chosen metric, not direct peak similarity.

## Validation and retained data

All 17 focused tests passed. A 48-trial core smoke passed with 1,771 full evaluations and six matching eight-arm initial-pool blocks. A 12-trial observation smoke checked 25 saved fitted embeddings. The final artifact audit passed for 11,418 full evaluations, excluding 45 late scores. It checked source hashes, peak-only selection, MSEs and full peak metrics, configuration differences, initial pools, pivot prefixes and 735 saved fitted arrays. Every selected score was independently recomputed and the PDF has 48 pages.

Recovered 21,509 proposed layouts, including unevaluated offspring, with candidate indices checked against all in-budget evaluations. Their site sets, parent indices, registering rounds and mutation operators are retained in per-trial candidate archives. All spectra, peak assignments, old MSE values, timings, configs, source/library provenance and logs remain available.

[Registered protocol](DISTANCE_DIMENSION_COMPARISON.md) · [Input plan](../../runs/distance_dimension_comparison.json) · [Runner](dimension_optimization.py)

[Full report](../../outputs/distance_dimension_comparison_20261128/REPORT.md) · [All 48 runs PDF](../../outputs/distance_dimension_comparison_20261128/plots/all_runs.pdf) · [Plot index](../../outputs/distance_dimension_comparison_20261128/plots/INDEX.md)

[Per-run CSV](../../outputs/distance_dimension_comparison_20261128/run_summary.csv) · [Aggregates](../../outputs/distance_dimension_comparison_20261128/aggregate.csv) · [Paired distances](../../outputs/distance_dimension_comparison_20261128/paired_distances.csv) · [Paired dimensions](../../outputs/distance_dimension_comparison_20261128/paired_dimensions.csv)

[Mutation/timing CSV](../../outputs/distance_dimension_comparison_20261128/mutation_and_timing.csv) · [Actual-pool embedding preservation](../../outputs/distance_dimension_comparison_20261128/embedding_preservation.csv) · [Artifact audit](../../outputs/distance_dimension_comparison_20261128/validation/artifact_audit.json)


[Secondary 128-evaluation report](../../outputs/distance_dimension_comparison_20261128/SECONDARY_128.md) · [Control-prefix check](../../outputs/distance_dimension_comparison_20261128/validation/control_prefix_comparison.json) · [Embedding preservation plots](../../outputs/distance_dimension_comparison_20261128/plots/embedding_preservation.png) · [Active coordinates](../../outputs/distance_dimension_comparison_20261128/plots/active_dimensions.png) · [Timing breakdown](../../outputs/distance_dimension_comparison_20261128/plots/timing_breakdown.png)
