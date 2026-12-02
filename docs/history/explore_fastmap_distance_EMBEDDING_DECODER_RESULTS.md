# FastMap gradient-decoder results — 29 November 2026

Implemented both the FMED paper's nearest-reference decoder and direct differentiation through the fitted FastMap projection. Both optimize continuous positions using bare-transition W1 calculations, then enforce unique grid occupancy and repair legal hops. The full spectrum and unchanged peak loss remain the outer evaluator; MSE is analysis-only.

**Neither decoder improved the true peak objective in this pilot.** All 12 paired decoder-versus-mixed peak-loss differences were unfavorable. Mean strict recall tied at 10 electrons and decreased at 20. This is one target per size and three seeds, with 128 evaluations per run; it does not rule out other latent proposal rules or longer searches.

| N | Mutation | Mean strict recall | Mean peak loss | Mean search seconds | Mean decoder seconds |
|---|---|---|---|---|---|
|10|mixed|6.3%|0.089273|75.4|0.00|
|10|embedding_decoder|6.3%|0.107004|81.9|4.51|
|10|projected_decoder|6.3%|0.107549|84.8|8.87|
|20|mixed|4.4%|0.128232|137.0|0.00|
|20|embedding_decoder|2.2%|0.137305|138.9|4.35|
|20|projected_decoder|1.5%|0.132100|145.8|8.09|

The direct decoder moved the resulting legal child closer to its requested point on 236/282 queries at 10 electrons (83.7%) and 144/284 at 20 (50.7%). The paper decoder did so on only 33/286 and 30/283, despite routinely reducing its own reference-distance loss. Grid assignment and approximate W1 embedding geometry therefore need separate diagnostics. Better coordinate placement did not translate into improved peaks.

All 18 trials completed. The independent audit re-scored all 2,304 retained spectra, reconstructed 54 fitted maps exactly, and checked all 1,135 decoded endpoints. Shared initial pools and first-round queries, six identical first-generation decoder-target blocks, and two historical seed-43 baseline prefixes were verified. 112 tests and 26 subtests passed before the pilot; three recovery tests passed after the monitoring fix.

Two coordinator read failures on the mounted filesystem interrupted early attempts. Their outputs and timings are retained. Recovery preserved all eleven already completed trials and ran the seven unfinished trials on identical frozen worker code. The final suite wall time, 17.78 minutes, includes the second interruption and recovery gap; finalization/auditing followed. All 100-electron runs remain stopped.

- [Design and implementation](EMBEDDING_DECODER.md).
- [Interpretation and paired comparisons](../../outputs/embedding_decoder_pilot_20261129_v2/INTERPRETATION.md).
- [All 18 trial plots](../../outputs/embedding_decoder_pilot_20261129_v2/plots/all_runs.pdf).
- [Convergence](../../outputs/embedding_decoder_pilot_20261129_v2/plots/convergence.png).
- [Decoder fidelity](../../outputs/embedding_decoder_pilot_20261129_v2/plots/decoding_diagnostics.png).
- [Exact pilot plan](../../runs/embedding_decoder_pilot.json).
- [Independent audit](../../outputs/embedding_decoder_pilot_20261129_v2/validation/independent_spectrum_audit.json).
