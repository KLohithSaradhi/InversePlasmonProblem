# Gradient-ranked legal moves: pilot results

Completed all 18 trials on 28 November 2026. The search-phase suite took 18.39 minutes of wall time, with 54 CPU-minutes of allocated search budgets. No trial failed; no gradient numerical failure was logged.

**This proxy did not establish a strict peak-recall advantage.** At 10 electrons it lowered mean true peak loss by 18.2% versus ordinary FastMap (all three paired seeds), while mean strict recall fell from 7.9% to 6.3%. At 20 electrons, mean peak loss was 3.1% higher and strict recall fell from 9.6% to 5.9%.

The random-hop control had higher mean strict recall than the gradient arm at 10 electrons and tied it at 20. Against random hops, gradient ranking won strict recall in one of three seeds at each size. The current evidence supports improving the proxy and checking alignment with the peak objective before allocating a longer search. This is an exploratory result on one target per size and three seeds; it does not establish a general algorithm ranking.

## Registered comparison

The pilot ran ordinary FastMap, random local hops plus FastMap, and gradient-ranked local hops plus FastMap on 10 and 20 electrons, with seeds 42, 43, 44. Every trial received 180 seconds of search wall time on one physical core. Configurations sharing a seed ran serially on the same core; the three seed blocks ran concurrently in randomized order. This is one target per particle count, with 21 and 45 target peaks respectively.

All methods used the paired forward backend, the susceptibility distance, the prior winning FastMap settings, gamma 0.01 and 6,001 frequencies. They shared their first four FastMap observations. The hybrid methods then attempted three unseen local hops followed by one FastMap exploration request. Once local neighbors were exhausted, the exploration stream continued. Its own search state was separate from the global incumbent used by the hop mechanism.

The differentiable proxy used a broadened spectrum, a normalized-CDF discrepancy and a log-intensity penalty. Its Hamiltonian gradient included the coupled Coulomb response. It ranked exact finite Hamiltonian changes from legal grid hops; it never chose the accepted incumbent. The unchanged true peak loss selected incumbents, while full-spectrum MSE stayed analysis-only. Strict recall is the fraction of target peaks matched within 0.02 at that peak-selected incumbent; it can decline when peak loss improves.

Proxy target preparation, forward/backward work, hop ranking, FastMap work and logging consumed the search budget. An in-flight full score finishing after the deadline was logged and excluded. Independent final verification happened after each trial's search budget and could not alter selection.

## Means across three paired seeds

| Electrons | Method | Strict recall | Precision | True peak loss | Passive MSE | Full evaluations | Proxy seconds |
|---:|---|---:|---:|---:|---:|---:|---:|
|10|FastMap|7.9%|7.9%|0.061438|1.151047|305.0|0.000|
|10|Random hops + FastMap|11.1%|11.1%|0.053787|1.062343|305.0|0.000|
|10|Gradient-ranked hops + FastMap|6.3%|6.3%|0.050230|1.071796|293.3|0.704|
|20|FastMap|9.6%|9.3%|0.116453|0.580171|172.7|0.000|
|20|Random hops + FastMap|5.9%|5.6%|0.117664|0.510916|176.7|0.000|
|20|Gradient-ranked hops + FastMap|5.9%|5.7%|0.120041|0.459108|168.7|1.771|

## Paired comparisons

| Electrons | Control | Gradient recall wins / ties / losses | Mean recall difference | Mean peak-loss difference |
|---:|---|---:|---:|---:|
|10|FastMap|1 / 1 / 1|-1.59 percentage points|-0.011207|
|10|Random hops + FastMap|1 / 0 / 2|-4.76 percentage points|-0.003557|
|20|FastMap|1 / 1 / 1|-3.70 percentage points|+0.003588|
|20|Random hops + FastMap|1 / 0 / 2|+0.00 percentage points|+0.002377|

## Timing and proposal diagnostics

Total gradient/proxy overhead per trial ranged from 0.533 to 2.394 seconds (1.33% of the search budget at the maximum), including saved gradient arrays. All 70 saved gradient matrices were finite. The full forward model and true peak scoring remained the dominant cost.

Spearman correlations between predicted proxy changes and actual true peak-loss changes among the selected, fully evaluated gradient proposals were:

| Electrons | Seed 42 | Seed 43 | Seed 44 |
|---:|---:|---:|---:|
|10|+0.292|+0.608|+0.260|
|20|-0.302|-0.176|-0.415|

Positive correlation means the two rankings agree. All three 20-electron correlations were negative. This is a conditional diagnostic of the proposals this policy selected, rather than an unbiased test of all possible moves. It suggests the present broadened CDF proxy needs work at 20 electrons. The ten-electron positive correlations did not translate into a consistent strict-recall gain.

Some hybrids exhausted the unseen neighbors of their incumbent and spent the remaining calls on FastMap exploration. Actual proposal/evaluation counts and last-improvement times are retained in the search diagnostics. The annealing stage is tied to wall time, so repeats are wall-time comparisons rather than fixed-evaluation trajectories.

## Validation and artifacts

All 99 repository unit tests passed. Focused tests cover the differentiable forward model, central finite differences and exact legal-hop matrix changes. A separate nine-trial smoke completed successfully. The full artifact audit rederives every saved true score and MSE, checks peak-only selection and deadline exclusion, verifies all six matched warm-start blocks, checks frozen source hashes and saved gradient/hop predictions, and checks that the run PDF has 18 pages. The final audit passed for all 4,282 full evaluations and 70 gradients; 4,264 evaluations were eligible within budget and 18 late scores were excluded. All six matched warm-start blocks agreed, and all 18 final incumbents passed independent verification. The logs contained 116 accepted peak-loss improvements that increased MSE, consistent with peak-only selection.

All 100-electron experiments remain stopped. This batched gradient prototype explicitly limits particle count to 30; no claim about its 100-electron cost or benefit follows from this pilot.

[Protocol](GRADIENT_PILOT.md) · [Input configuration](../../runs/gradient_pilot.json) · [Gradient implementation](gradient_moves.py) · [Runner](gradient_pilot.py)

[Full report](../../outputs/gradient_pilot_20261128/REPORT.md) · [Every run PDF](../../outputs/gradient_pilot_20261128/plots/all_runs.pdf) · [Plot index](../../outputs/gradient_pilot_20261128/plots/INDEX.md)

[Per-run CSV](../../outputs/gradient_pilot_20261128/run_summary.csv) · [Paired comparisons](../../outputs/gradient_pilot_20261128/paired_comparisons.csv) · [Timing/search diagnostics](../../outputs/gradient_pilot_20261128/timing_and_search_diagnostics.csv) · [Proposal outcomes](../../outputs/gradient_pilot_20261128/proposal_outcomes.csv)

[Proxy alignment plot](../../outputs/gradient_pilot_20261128/plots/proxy_alignment.png) · [Final artifact audit](../../outputs/gradient_pilot_20261128/validation/artifact_audit.json) · [Validation details](../../outputs/gradient_pilot_20261128/validation/README.md)

