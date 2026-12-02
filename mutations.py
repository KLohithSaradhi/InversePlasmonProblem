"""Feasible, duplicate-aware proposals on fixed-cardinality grid occupancy sets."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import combinations
import math

import numpy as np

from distances import GridConfigurationCodec


@dataclass(frozen=True)
class GridSamplingConfig:
    local_probability: float = 0.7
    relocation_probability: float = 0.2
    restart_probability: float = 0.1
    max_relocated_electrons: int = 3
    attempts_per_child: int = 100
    half_swap_probability: float = 0.0

    def __post_init__(self):
        probabilities = [self.local_probability, self.relocation_probability,
                         self.restart_probability, self.half_swap_probability]
        if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0 for p in probabilities):
            raise ValueError("sampling probabilities must be finite and nonnegative")
        if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-12, rel_tol=0):
            raise ValueError("sampling probabilities must sum to one")
        for name in ("max_relocated_electrons", "attempts_per_child"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class SamplingBatch:
    sites: list[tuple[int, ...]] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    parent_indices: list[int | None] = field(default_factory=list)
    attempts: int = 0
    duplicate_rejections: int = 0
    unavailable_moves: int = 0
    stop_reason: str = "requested_count_reached"

    def diagnostics(self):
        return {
            "generated": len(self.sites), "operator_counts": dict(Counter(self.operators)),
            "attempts": self.attempts, "duplicate_rejections": self.duplicate_rejections,
            "unavailable_moves": self.unavailable_moves, "stop_reason": self.stop_reason,
        }


class MixedGridSampler:
    """Sample distinct occupancy keys before paying for any model evaluation.

    Proposals are heuristic optimization moves, not an equilibrium physical
    sampling process. Accepted offspring proportions can differ from requested
    probabilities because duplicates or unavailable moves are rejected.
    """

    def __init__(self, problem, *, config=None, seed=42):
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.codec = GridConfigurationCodec(problem)
        self.config = config or GridSamplingConfig()
        self.rng = np.random.default_rng(seed)
        self.seen = set()
        self.capacity = math.comb(self.codec.problem.n_grid_sites, self.codec.problem.n_points)
        self.totals = Counter()
        # Exact central block exchange requires a grid symmetric about the box
        # centre. Other axes can still supply swaps on a rectangular domain.
        self._half_swap_axes = tuple(
            axis for axis, extent in enumerate(self.codec.problem.grid_shape)
            if extent > 1 and math.isclose(
                (extent - 1) * self.codec.problem.grid_spacing,
                self.codec.problem.bounds[axis], rel_tol=0,
                abs_tol=16 * np.finfo(float).eps * max(1.0, self.codec.problem.bounds[axis])))
        if self.config.half_swap_probability > 0 and not self._half_swap_axes:
            raise ValueError("half swaps require a nontrivial axis with a grid-aligned upper bound")

    def register(self, keys):
        """Exclude already existing configurations (including their relabelings)."""
        self.seen.update(self.codec.validate_sites(key) for key in keys)

    def _uniform(self):
        sites = self.rng.choice(
            self.codec.problem.n_grid_sites, self.codec.problem.n_points, replace=False,
        )
        return tuple(sorted(int(site) for site in sites))

    def local_hops(self, sites):
        """All legal (occupied, empty) axial nearest-neighbor moves; no wrapping."""
        sites = self.codec.validate_sites(sites)
        occupied, shape = set(sites), self.codec.problem.grid_shape
        hops = []
        for source in sites:
            coordinates = list(np.unravel_index(source, shape))
            for axis, extent in enumerate(shape):
                for step in (-1, 1):
                    neighbor = coordinates.copy()
                    neighbor[axis] += step
                    if 0 <= neighbor[axis] < extent:
                        destination = int(np.ravel_multi_index(tuple(neighbor), shape))
                        if destination not in occupied:
                            hops.append((source, destination))
        return hops

    def _local(self, sites):
        hops = self.local_hops(sites)
        if not hops:
            return None
        source, destination = hops[int(self.rng.integers(len(hops)))]
        return tuple(sorted((set(sites) - {source}) | {destination}))

    def _relocate(self, sites):
        empty = np.setdiff1d(np.arange(self.codec.problem.n_grid_sites), sites, assume_unique=True)
        maximum = min(self.config.max_relocated_electrons, len(sites), len(empty))
        if maximum == 0:
            return None
        count = int(self.rng.integers(1, maximum + 1))
        removed = self.rng.choice(sites, size=count, replace=False)
        added = self.rng.choice(empty, size=count, replace=False)
        return tuple(sorted((set(sites) - set(removed)) | set(added)))

    def swap_halves(self, sites, axis):
        """Exchange equal blocks about the box centre without reflecting them.

        An odd-length axis has a central grid plane, which stays fixed. For
        example, [0, 1 | 2 | 3, 4] becomes [3, 4 | 2 | 0, 1]. The permutation
        preserves occupancy and applying it twice restores the parent.
        """
        sites = self.codec.validate_sites(sites)
        if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or axis not in self._half_swap_axes:
            raise ValueError("half-swap axis must be nontrivial and have a grid-aligned upper bound")
        shape = self.codec.problem.grid_shape
        indices = np.array(np.unravel_index(sites, shape))
        coordinate = indices[axis].copy()
        half, right_start = shape[axis] // 2, (shape[axis] + 1) // 2
        indices[axis, coordinate < half] += right_start
        indices[axis, coordinate >= right_start] -= right_start
        return self.codec.validate_sites(np.ravel_multi_index(tuple(indices), shape))

    @staticmethod
    def _validate_count(count):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")

    def initial_pool(self, count):
        """Uniform distinct configurations; may be smaller if the space is tiny."""
        self._validate_count(count)
        batch = SamplingBatch()
        target = min(count, self.capacity - len(self.seen))
        if self.capacity <= 10000 and self.capacity * self.codec.problem.n_points <= 1000000:
            # Exact enumeration avoids coupon-collector retries near exhaustion.
            options = [key for key in combinations(range(self.codec.problem.n_grid_sites), self.codec.problem.n_points)
                       if key not in self.seen]
            selected = self.rng.choice(len(options), target, replace=False) if target else []
            for index in selected:
                self._accept(batch, options[int(index)], "initial_uniform", None)
            batch.attempts = target
        else:
            while len(batch.sites) < target and batch.attempts < count * self.config.attempts_per_child:
                batch.attempts += 1
                key = self._uniform()
                if key in self.seen:
                    batch.duplicate_rejections += 1
                    continue
                self._accept(batch, key, "initial_uniform", None)
        return self._finish(batch, count)

    def children(self, parents, count, *, probabilities=None):
        """Mixed offspring; return a partial batch with a precise stopping reason."""
        self._validate_count(count)
        parents = [self.codec.validate_sites(parent) for parent in parents]
        if not parents:
            raise ValueError("at least one parent is required")
        self.register(parents)
        weights = np.ones(len(parents)) if probabilities is None else np.asarray(probabilities, dtype=float)
        if weights.shape != (len(parents),) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.max(initial=0) <= 0:
            raise ValueError("parent probabilities must be finite, nonnegative, and have positive total")
        weights = weights / weights.max()
        weights = weights / weights.sum()
        batch = SamplingBatch()
        mixture = [self.config.local_probability, self.config.relocation_probability, self.config.restart_probability]
        # Keep the original three-way draw when disabled, preserving seeded
        # historical searches and their random-number consumption.
        if self.config.half_swap_probability > 0:
            mixture.append(self.config.half_swap_probability)
        while len(batch.sites) < count and batch.attempts < count * self.config.attempts_per_child:
            if len(self.seen) >= self.capacity:
                break
            batch.attempts += 1
            operator = int(self.rng.choice(len(mixture), p=mixture))
            if operator == 2:
                parent_index, key, name = None, self._uniform(), "restart"
            else:
                parent_index = int(self.rng.choice(len(parents), p=weights))
                if operator == 0:
                    key, name = self._local(parents[parent_index]), "local"
                elif operator == 1:
                    key, name = self._relocate(parents[parent_index]), "relocation"
                else:
                    axis = int(self.rng.choice(self._half_swap_axes))
                    key = self.swap_halves(parents[parent_index], axis)
                    name = f"half_swap_axis_{axis}"
            if key is None:
                batch.unavailable_moves += 1
                continue
            if key in self.seen:
                batch.duplicate_rejections += 1
                continue
            self._accept(batch, key, name, parent_index)
        return self._finish(batch, count)

    def _accept(self, batch, key, operator, parent):
        key = self.codec.validate_sites(key)
        self.seen.add(key)
        batch.sites.append(key)
        batch.operators.append(operator)
        batch.parent_indices.append(parent)

    def _finish(self, batch, requested):
        if len(batch.sites) < requested:
            batch.stop_reason = "grid_space_exhausted" if len(self.seen) == self.capacity else "sampling_attempt_limit"
        self.totals.update(batch.operators)
        self.totals["attempts"] += batch.attempts
        self.totals["duplicate_rejections"] += batch.duplicate_rejections
        self.totals["unavailable_moves"] += batch.unavailable_moves
        return batch

    def diagnostics(self):
        return {"config": asdict(self.config), "unique_configurations": len(self.seen),
                "configuration_space_size": self.capacity, "counts": dict(self.totals)}
