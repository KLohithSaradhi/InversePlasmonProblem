# Gradient decoding of FastMap mutation targets

The implementation is opt-in through `solver.mutation`; ordinary grid sampling
is unchanged when it is omitted. Only uniform bare-transition W1 is currently
supported, and this experimental decoder is limited to at most 30 electrons.

Each completed round freezes its fitted FastMap, chooses two terminal elites,
interpolates their coordinates with a random weight in [0.15,0.6], and adds small
isotropic noise on active coordinates. The nearest ten pool objects supply
reference distances and the nearest object supplies the initial positions.

`objective: anchor_distances` implements the supplied FMED paper's nearest-
reference distance-stress objective. `objective: projection` differentiates
through the existing fitted FastMap out-of-sample equations and minimizes actual
coordinate error instead. The latter omits numerically negligible pivot axes:
pivot length must exceed 8 sqrt(machine epsilon) times max(1, largest pivot).
Both arms restrict proposal noise to these stable axes. The projection arm also
omits them from its inner objective. This stabilizes decoding only; the fitted
FastMap and outer search are not changed. Axes and tolerances are recorded.

Continuous decoding uses 16 normalized-gradient steps, bounded backtracking,
domain bounds, a four-grid-step coordinate trust region around the initial
layout, and a collision guard at one fifth of the grid spacing. It recomputes
the production finite-temperature transition eligibility at every trial step.
There is no smoothing of W1 or occupations: gradients apply within each active
set and ordering. Backtracking keeps only exact decoder-loss improvements.

The Hamiltonian eigendecomposition is evaluated once per loss call. Exact W1
uses fixed quantile interval weights for each pair of transition counts. No
frequency sweep, dielectric eigensystem, full spectrum, peak score, MSE, or
target electron positions is used by the decoder.

Continuous layouts are assigned to distinct grid sites with minimum squared
displacement. Up to two repair steps rank legal axial hops by the decoder
gradient, then test up to eight hops with the exact inner loss. The best unseen
endpoint encountered is retained; it need not improve over the initialization.
Every endpoint's inner score is independently checked using the production
descriptor/distance (and production projection in projected mode).

80% of child slots, rounded down, are attempted through decoding. The remaining
slots are uniform restarts. If decoding yields no unseen child or a numerical
failure, its slot uses the original mixed-policy sampler. Parent/source IDs,
latent targets, references, positions, transition calls, backtracking traces,
snapping/repair loss, coordinate errors, statuses, and timing breakdowns are
recorded. Rejected repair candidates are not added to the global generated set.

The initial calibration showed a substantive distinction: improving FMED's
anchor-distance objective need not reduce coordinate error in the existing W1
embedding. This motivated a third, direct-projection arm before the full pilot.
The calibration at 8D and 16D is a decoding diagnostic, not a spectral search.

## Pilot

[Plan](../../runs/embedding_decoder_pilot.json): mixed / paper decoder / direct
projection decoder × 10/20 electrons × seeds 42/43/44 = 18 trials, each with 128
unique true evaluations, pool 64, eight starts, 64 evaluations per round, and 16
requested dimensions. Shared initial pools and first-round queries are checked.
Seed blocks run on separate physical cores in randomized trial order. Both
decoders retain the global incumbent and use the same outer FastMap search.

Only the unchanged true peak loss selects incumbents. Full 6,001-frequency
spectra, MSE, strict recall, timing events and frozen source snapshots are saved.
Search time includes all decoding and logging; verification is outside the
evaluation budget. This is a fixed-evaluation comparison and overhead must also
be considered. One target per size and three seeds provide exploratory evidence.

The 100-electron optimization jobs remain stopped.

## Recovery

Live progress files are optional: transient filesystem read errors must not stop
the numerical workers. A failed coordinator can be resumed with
`python -m explore.fastmap_distance.resume_decoder_pilot --output OUTPUT --reference-root REPO`.
The recovery coordinator validates the adjacent `OUTPUT_runtime` manifest,
retains completed trials, archives partial outputs and logs under `attempts`,
and reruns only unfinished trials on the original physical CPUs and frozen
worker code. Recovery coordinator sources and their hashes are archived
separately; the experimental algorithm is not modified during recovery.
