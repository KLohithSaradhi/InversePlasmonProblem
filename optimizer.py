"""Adapter replacing FastMapBBO's Gaussian offspring with mixed grid proposals."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import importlib
from pathlib import Path
import sys
import time
import numpy as np

from distances import SusceptibilityDistance, make_distance
from mutations import GridSamplingConfig, MixedGridSampler
from instrumentation import computation_event


def _load_fastmap(source=None):
    """Use the single in-repository FastMap implementation."""
    import fastmap
    return fastmap


def create_optimizer(problem, *, pool_size=32, run=None, search=None, embedding=None,
                     sampling=None, frequency=None, distance=None, fastmap_source=None, evaluation_callback=None,
                     mutation=None):
    """Construct the external ask/tell optimizer with grid-native resampling.

    Objective loss is supplied later, through minimize(problem.evaluate) or
    ask/tell. Signature work is separately reported and is not a full-spectrum
    objective call. Configuration deduplication is global for this optimizer.
    """
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size < 1:
        raise ValueError("pool_size must be a positive integer")
    run = {"seed": 42, "evaluation_budget": 100, "cache_objectives": True, **(run or {})}
    search = {"num_starts": 4, "round_evaluation_budget": 20,
              "embedding_mode": "refit", "pool_update": "retain_elites", **(search or {})}
    if not run["cache_objectives"]:
        raise ValueError("grid deduplication requires cache_objectives=true")
    if {"initial_sigma", "sigma_scale", "sigma_decay"} & set(search):
        raise ValueError("Gaussian sigma settings are unused; configure the sampling section instead")
    metric = make_distance(problem, distance, frequency=frequency)
    fastmap = _load_fastmap(fastmap_source)
    from fastmap import build_config
    from fastmap import elite_probabilities

    config = build_config({"optimizer": "hierarchical_local_search", "run": run,
                           "search": search, "embedding": embedding or {}}, fastmap.HierarchicalLocalSearchConfig)
    sampling_config = GridSamplingConfig(**(sampling or {}))
    sampler = MixedGridSampler(problem, config=sampling_config, seed=config.run.seed)
    decoder = None
    if mutation is not None:
        from decoder import EmbeddingDecoderMutation
        if metric.settings().get('type') != 'bare_transitions' or metric.settings().get('weighting') != 'uniform':
            raise ValueError('Embedding decoder requires uniform bare-transition W1')
        decoder = EmbeddingDecoderMutation(problem, mutation, config.run.seed)
    initial = sampler.initial_pool(min(pool_size, sampler.capacity))
    if not initial.sites:
        raise RuntimeError("failed to sample any initial configuration")
    starts = min(config.search.num_starts, len(initial.sites))
    config = replace(config, search=replace(config.search, num_starts=starts))

    class GridHierarchicalOptimizer(fastmap.HierarchicalLocalSearchOptimizer):
        def __init__(self):
            self.sampler, self.metric = sampler, metric
            self._sampling_done = False
            self._draining_archive = False
            self._drained_evaluations = 0
            self._evaluation_history = []
            self._incumbent_metrics = None
            self._analysis_min_mse = None
            self._grid_sampling_record = {**initial.diagnostics(), "operators": initial.operators}
            super().__init__(
                config, candidates=[sampler.codec.decode(sites) for sites in initial.sites],
                embedding_fn=metric.signature, distance_fn=metric.between_signatures,
            )

        def _ask(self):
            while not self._sampling_done:
                local = self._state.ask(self.num_tell)
                if local is not None:
                    return self._pool_indices[local]
                previous = self._round_record(completed=True)
                moves, starts = self._state.total_moves, self._state.starts_completed
                self._generate_pool()
                if not self._sampling_done:
                    self._history.append(previous)
                    self._completed_moves += moves
                    self._completed_starts += starts
            # A finite or exhausted proposal space must not leave already
            # generated configurations unevaluated merely because search missed them.
            self._draining_archive = True
            for index in range(len(self.candidates)):
                if index not in self.context.evaluator.cache:
                    return index
            return None

        def _tell(self, index, loss):
            # FastMapBBO also calls this hook for cached scores. Only a fresh
            # accepted loss increments num_tell and creates a plotted iteration.
            if len(self._evaluation_history) < self.num_tell:
                self._evaluation_history.append({
                    "evaluation": self.num_tell, "candidate_index": int(index),
                    "loss": float(loss), "best_objective": self.context.evaluator.best_objective,
                    "round": self._round_number,
                    "phase": "archive_drain" if self._draining_archive else "local_search",
                })
                if (problem.objective or {}).get("type") == "peaks":
                    metrics = problem._last_evaluation_metrics
                    candidate = problem._last_evaluation_candidate
                    if metrics is None or candidate is None or not np.array_equal(candidate.reshape(-1), self.candidates[index]):
                        raise ValueError("peak ask/tell requires metrics from problem.evaluate on the requested candidate")
                    row = self._evaluation_history[-1]
                    row.update({k: v for k, v in metrics.items() if not isinstance(v, (list, dict)) and k != "objective"})
                    row["peak_details"] = {k: metrics[k] for k in ("candidate_peaks", "assignments")}
                    if self.context.evaluator.best_index == index:
                        self._incumbent_metrics = metrics
                    self._analysis_min_mse = min(metrics["spectrum_mse"], self._analysis_min_mse if self._analysis_min_mse is not None else float("inf"))
                    row.update(incumbent_spectrum_mse=self._incumbent_metrics["spectrum_mse"],
                               incumbent_spectrum_rmse=self._incumbent_metrics["spectrum_rmse"],
                               analysis_min_spectrum_mse=self._analysis_min_mse)
                if evaluation_callback is not None:
                    evaluation_callback(dict(self._evaluation_history[-1]))
            if self._draining_archive:
                self._drained_evaluations += 1
            else:
                super()._tell(index, loss)

        def _generate_pool(self):
            config = self.config.search
            elites = self._elite_records()
            parent_ids = [index for index, _ in elites]
            weights = elite_probabilities([score for _, score in elites], config.temperature)
            if getattr(config, "retain_global_best", False):
                # The shared algorithm owns incumbent priority and pool slots;
                # only offspring generation is problem-specific here.
                retained = self._retained_indices(elites)
            else:
                retained = parent_ids[:self._pool_size - 1] if config.pool_update == "retain_elites" else []
            if decoder is None:
                batch = sampler.children(
                    [sampler.codec.encode(self.candidates[index]) for index in parent_ids],
                    self._pool_size - len(retained), probabilities=weights,
                )
            else:
                batch = decoder.children(sampler, metric, self._model, self._points,
                    self._pool_indices, self.candidates, parent_ids, weights,
                    self._pool_size - len(retained), self._round_number)
            if not batch.sites:
                self._sampling_done = True
                self._completion_reason = batch.stop_reason
                self._grid_sampling_record["next_batch_failure"] = batch.diagnostics()
                return
            child_ids = self._register_candidates([sampler.codec.decode(sites) for sites in batch.sites])
            pool = retained + child_ids
            # A partial final batch keeps the fixed pool size by retaining
            # existing IDs/scores, without recomputing their signatures or losses.
            for index in self._pool_indices + list(range(len(self.candidates))):
                if len(pool) == self._pool_size:
                    break
                if index not in pool:
                    pool.append(index)
            parents = [None if index is None else parent_ids[index] for index in batch.parent_indices]
            self._grid_sampling_record = {
                **batch.diagnostics(), "operators": batch.operators,
                "fallback_retained": len(pool) - len(retained) - len(child_ids),
            }
            self._start_pool(pool, child_ids, parents, None)

        def _start_pool(self, indices, children, parents, sampling_sigma):
            super()._start_pool(indices, children, parents, sampling_sigma)
            # Also needed for a partial replace_all pool supplemented with old IDs.
            if children and not any(indices[int(local)] in children for local in self._state.starts):
                local = self._local_indices[int(self.context.search_rng.choice(children))]
                self._state.starts[int(self.context.search_rng.integers(len(self._state.starts)))] = local

        def _round_record(self, completed):
            result = super()._round_record(completed)
            result["grid_sampling"] = deepcopy(self._grid_sampling_record)
            result["evaluations"] -= self._drained_evaluations
            return result

        def _result_details(self):
            result = super()._result_details()
            resolved = asdict(self.config)
            for unused in ("initial_sigma", "sigma_scale", "sigma_decay"):
                resolved["search"].pop(unused)
            result["diagnostics"].update({
                "grid_sampler": sampler.diagnostics(), "distance": metric.diagnostics(),
                "archive_drain_evaluations": self._drained_evaluations,
                "external_fastmap_module": str(Path(fastmap.__file__).resolve()),
                "evaluation_history": deepcopy(self._evaluation_history),
                "objective_loss_history": [row["loss"] for row in self._evaluation_history],
                "effective_settings": {
                    "pool_size": self._pool_size, "requested_pool_size": pool_size,
                    "run": resolved["run"], "embedding": resolved["embedding"],
                    "search": resolved["search"], "sampling": asdict(sampling_config),
                    "distance": metric.settings(),
                    "objective": problem.objective_settings(),
                },
            })
            if decoder is not None:
                result['diagnostics']['embedding_decoder'] = deepcopy(decoder.diagnostics())
                result['diagnostics']['effective_settings']['mutation'] = asdict(decoder.config)
            # Preserve the historical diagnostics field for susceptibility runs;
            # spectrum runs use the generic distance field without mislabeling it.
            if isinstance(metric, SusceptibilityDistance):
                result["diagnostics"]["susceptibility_distance"] = metric.diagnostics()
            return result

    return GridHierarchicalOptimizer()


def solve(problem, **settings):
    """Run full-spectrum minimization and return the common solver result."""
    from solver_types import SolverResult

    if problem.target_spectrum is None:
        raise ValueError("set target_spectrum before solving")
    optimizer = create_optimizer(problem, **settings)
    objective_timings = []

    def timed_objective(candidate):
        clock = time.perf_counter()
        status = "failed"
        try:
            value = problem.evaluate(candidate)
            status = "complete"
            return value
        finally:
            objective_timings.append(time.perf_counter() - clock)
            computation_event("objective", evaluation=len(objective_timings),
                              seconds=objective_timings[-1], status=status)

    result = optimizer.minimize(timed_objective)
    result.diagnostics["objective_timing_seconds"] = objective_timings
    result.diagnostics["objective_total_seconds"] = sum(objective_timings)
    return SolverResult(
        result.best_candidate.copy(), result.best_objective, result.evaluations,
        result.best_objective_history, result.diagnostics,
    )
