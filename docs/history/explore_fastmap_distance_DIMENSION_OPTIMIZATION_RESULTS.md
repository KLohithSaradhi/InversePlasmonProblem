# Controlled FastMap dimension comparison: results

Completed 24 fresh trials on 28 November 2026. Search-suite wall time: 24.61 minutes. All trials completed and all selected scores passed independent verification.

The comparison varies only FastMap embedding dimensions (3, 8, 12, 16). It holds mutation mechanics and probabilities, susceptibility Frobenius distance at frequency 0.1, true peak loss, targets, physical constants and remaining search settings fixed. Initial 32-candidate pools match across arms for each target/seed. Later starts and trajectories may differ as the embedding changes.

There is one target each at 10 and 20 electrons and three paired seeds (42,43,44). Every trial has 180 seconds of search wall time on one physical core. Configurations in each seed block run serially on the same core in randomized N/dimension order; seed blocks run concurrently. All true scores use the paired backend, gamma 0.01 and 6,001 frequencies. Only true peak loss selects the incumbent. MSE is logged for analysis.

## Interpretation

For the tested ten-electron target, **12 dimensions had the highest mean strict
recall: 12.7%, compared with 1.6% at three dimensions**. Its mean true peak
loss was 12.4% lower. Recall improved in two matched seeds and tied in one;
peak loss improved in all three. Eight dimensions produced the lowest mean peak
loss (0.050035, an 18.0% reduction), with 9.5% mean recall.

For the twenty-electron target, **three dimensions had the highest mean strict
recall and lowest mean peak loss**. Sixteen dimensions lost on both metrics in
all three matched seeds. Greater distance fidelity did not produce better
optimization for this target.

For further work on these particular cases, 12 dimensions is the candidate to
carry forward when precise peak matching is primary at ten electrons; eight is
also useful if minimizing the existing scalar peak loss is primary. Keep three
as the twenty-electron reference. These are exploratory choices from one target
per size and three seeds, rather than general defaults.

The three-dimensional baselines here are fresh equal-wall-time trials. Their
final recall can differ from the earlier pilot because a different number of
completed evaluations can select a later, lower-loss candidate with worse
recall. In this experiment, ten-electron trials at three dimensions encountered
22.2% mean best recall but finished at 1.6%; twelve-dimensional trials also
encountered 22.2% but finished at 12.7%. That retrospective diagnostic is recorded
without changing selection or the objective.

## Means across three matched seeds

| Electrons | Dimensions | Strict peak recall | Precision | True peak loss | Passive MSE | Full evaluations | Completed rounds |
|---:|---:|---:|---:|---:|---:|---:|---:|
|10|3|1.6%|1.6%|0.060997|1.192096|304.3|18.3|
|10|8|9.5%|9.5%|0.050035|1.110576|309.3|19.0|
|10|12|12.7%|12.7%|0.053437|1.076393|310.3|19.0|
|10|16|11.1%|11.1%|0.057471|1.109294|307.3|18.7|
|20|3|9.6%|9.3%|0.116453|0.580171|177.3|10.7|
|20|8|7.4%|7.2%|0.117575|0.469583|174.3|10.7|
|20|12|4.4%|4.2%|0.130486|0.532519|171.0|10.3|
|20|16|3.0%|2.8%|0.131721|0.571400|176.7|10.7|

Strict recall means target peaks matched within 0.02 at the peak-loss-selected incumbent. It is not the maximum recall seen during search.

## Matched comparisons against three dimensions

| Electrons | Dimensions | Recall wins / ties / losses | Mean recall change | Mean peak-loss change |
|---:|---:|---:|---:|---:|
|10|8|2 / 1 / 0|+7.94 percentage points|-0.010963|
|10|12|2 / 1 / 0|+11.11 percentage points|-0.007560|
|10|16|3 / 0 / 0|+9.52 percentage points|-0.003526|
|20|8|0 / 2 / 1|-2.22 percentage points|+0.001121|
|20|12|1 / 0 / 2|-5.19 percentage points|+0.014033|
|20|16|0 / 0 / 3|-6.67 percentage points|+0.015267|

These are exploratory paired observations on three seeds and a single target per size. The lower-dimensional elbow study measures distance reconstruction; this experiment measures optimization under that distance. Improved reconstruction does not itself guarantee better peak matching, and lower peak loss can coincide with lower strict recall.

## Timing, mutation and validation

Initialization, signature/embedding work, mutation, true scoring and ordinary logging consume the search budgets. Late in-flight scores are retained and excluded from selection. Independent final verification and algorithm-diagnostic serialization are outside the search budgets for every arm. The timing CSV separates true forward/scoring, signature creation, raw distance callbacks and other search time; that residual includes embedding arithmetic, mutation and logging.

Recovered 11,041 proposed candidate layouts, including unevaluated offspring. Their candidate indices were checked against every in-budget true evaluation. Per-candidate archives record sites, parent indices, registering round and mutation operator. Local-hop row reordering and actual operator counts are recorded as diagnostics; this experiment does not change the canonical matrix alignment.

Seven focused tests and all 24 short smoke trials passed. The final artifact audit passed for 5,815 full evaluations, excluding 23 late scores from selection. All six initial-pool blocks match, configurations differ only in dimension count, all full-spectrum MSEs and true peak scores were rederived, and the all-runs PDF has 24 pages.

The previous 100-electron experiments remain stopped. The frozen runtime and source hashes are archived with the results.

[Registered protocol](DIMENSION_OPTIMIZATION.md) · [Input plan](../../runs/embedding_dimension_comparison.json) · [Runner](dimension_optimization.py)

[Full report](../../outputs/embedding_dimension_comparison_20261128/REPORT.md) · [All 24 runs PDF](../../outputs/embedding_dimension_comparison_20261128/plots/all_runs.pdf) · [Plot index](../../outputs/embedding_dimension_comparison_20261128/plots/INDEX.md)

[Run CSV](../../outputs/embedding_dimension_comparison_20261128/run_summary.csv) · [Aggregates](../../outputs/embedding_dimension_comparison_20261128/aggregate.csv) · [Paired comparisons](../../outputs/embedding_dimension_comparison_20261128/paired_comparisons.csv)

[Mutation and timing diagnostics](../../outputs/embedding_dimension_comparison_20261128/mutation_and_timing.csv) · [Final audit](../../outputs/embedding_dimension_comparison_20261128/validation/artifact_audit.json)

