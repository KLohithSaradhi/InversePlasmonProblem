"""Cached grid-configuration signatures for susceptibility and sampled spectra."""

from __future__ import annotations

import math
import time
from decimal import Decimal, ROUND_CEILING
from numbers import Real

import numpy as np
import torch

from forward import forward_pass, interaction_matrices, susceptibility_from_eigensystem
from problem import PlasmonProblem
from instrumentation import computation_event


class GridConfigurationCodec:
    """Unlabeled occupancy sets encoded as sorted unique C-order grid-site IDs."""

    def __init__(self, problem: PlasmonProblem):
        if problem.grid_spacing is None:
            raise ValueError("FastMapSolver requires grid_spacing")
        # Keep a snapshot so later changes to a caller's target/config cannot
        # silently invalidate cached geometry signatures.
        config = problem.to_config()
        config.pop("target_spectrum", None)
        self.problem = PlasmonProblem.from_config(config)

    def validate_sites(self, sites):
        values = np.asarray(sites)
        if values.shape != (self.problem.n_points,) or values.dtype.kind not in "iu":
            raise ValueError("site IDs must be an integer vector with n_points entries")
        if np.any(values < 0) or np.any(values >= self.problem.n_grid_sites):
            raise ValueError("site ID lies outside the grid")
        values = np.sort(values.astype(np.int64))
        if np.unique(values).size != len(values):
            raise ValueError("only one electron may occupy each grid site")
        return tuple(int(value) for value in values)

    def encode(self, candidate):
        """Convert flat coordinates or a K x N matrix to a canonical occupancy key."""
        positions = self.problem.coordinates(candidate).numpy()
        indices = np.rint(positions / self.problem.grid_spacing).astype(np.int64)
        sites = np.ravel_multi_index(tuple(indices), self.problem.grid_shape)
        return self.validate_sites(sites)

    def decode(self, sites):
        """Convert an occupancy key to flat coordinates in canonical site order."""
        sites = self.validate_sites(sites)
        indices = np.array(np.unravel_index(sites, self.problem.grid_shape), dtype=np.float64)
        return (indices * self.problem.grid_spacing).reshape(-1)


class _CachedGridDistance:
    """Cache signatures by canonical occupancy; count all attempts and their cost."""

    def __init__(self, problem):
        self.codec = GridConfigurationCodec(problem)
        self.problem = self.codec.problem
        self._cache = {}
        self.cache_hits = 0
        self.signature_attempts = 0
        self.signature_evaluations = 0
        self.failed_signature_evaluations = 0
        self.signature_seconds = 0.0
        self.signature_timing_samples = []
        self.distance_calls = 0
        self.distance_seconds = 0.0
        self.distance_min_seconds = None
        self.distance_max_seconds = 0.0
        self.distance_timing_samples = []

    def signature(self, candidate):
        return self.signature_from_sites(self.codec.encode(candidate))

    def signature_from_sites(self, sites):
        key = self.codec.validate_sites(sites)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        started = time.perf_counter()
        self.signature_attempts += 1
        try:
            with torch.no_grad():
                signature = np.asarray(self._compute_signature(key)).copy()
            if not np.isfinite(signature).all():
                raise ValueError("distance signature contains nonfinite values")
            signature.setflags(write=False)
            self._cache[key] = signature
            self.signature_evaluations += 1
            return signature
        except Exception:
            self.failed_signature_evaluations += 1
            raise
        finally:
            elapsed = time.perf_counter() - started
            self.signature_seconds += elapsed
            self.signature_timing_samples.append({"sites": list(key), "seconds": elapsed,
                                                   "status": "complete" if key in self._cache else "failed"})
            computation_event("signature", sites=list(key), seconds=elapsed, type=self.settings()["type"],
                              status="complete" if key in self._cache else "failed")

    def _record_distance_time(self, elapsed):
        self.distance_calls += 1
        self.distance_seconds += elapsed
        self.distance_min_seconds = elapsed if self.distance_min_seconds is None else min(self.distance_min_seconds, elapsed)
        self.distance_max_seconds = max(self.distance_max_seconds, elapsed)
        if len(self.distance_timing_samples) < 256:
            self.distance_timing_samples.append(elapsed)

    def __call__(self, left, right):
        return self.between_signatures(self.signature(left), self.signature(right))

    def diagnostics(self):
        return {
            **self.settings(), "cached_configurations": len(self._cache),
            "signature_attempts": self.signature_attempts, "signature_evaluations": self.signature_evaluations,
            "failed_signature_evaluations": self.failed_signature_evaluations,
            "cache_hits": self.cache_hits, "signature_seconds": self.signature_seconds,
            "signature_timing_samples": self.signature_timing_samples,
            "distance_calls": self.distance_calls, "distance_seconds": self.distance_seconds,
            "distance_mean_seconds": self.distance_seconds / self.distance_calls if self.distance_calls else None,
            "distance_min_seconds": self.distance_min_seconds, "distance_max_seconds": self.distance_max_seconds,
            "distance_timing_samples_first_256_seconds": self.distance_timing_samples,
        }


class SusceptibilityDistance(_CachedGridDistance):
    """d(A,B) = ||chi_A(omega_ref) - chi_B(omega_ref)||_F.

    omega_ref defaults to the first configured frequency, not the lowest value
    or an automatically inserted zero. Only that response matrix is computed:
    no dielectric eigensystems, EELS, or full frequency sweep is needed.

    Rows/columns correspond to sorted occupied site IDs. This removes particle
    relabeling, not translations/rotations or discontinuities in sorted-site rank.
    Equal signatures can still arise from different configurations, so this is
    a pseudometric on configurations rather than a guarantee of discrimination.
    """

    def __init__(self, problem: PlasmonProblem, *, frequency=None):
        super().__init__(problem)
        self.frequency = float(self.problem.frequencies[0] if frequency is None else frequency)
        if not math.isfinite(self.frequency) or self.frequency < 0:
            raise ValueError("reference frequency must be finite and nonnegative")
    def _compute_signature(self, key):
        positions = torch.from_numpy(self.codec.decode(key)).reshape(
            self.problem.n_dimensions, self.problem.n_points,
        )
        distances = torch.linalg.vector_norm(positions.T[:, None] - positions.T[None, :], dim=-1)
        physical = self.problem.physical
        _, h = interaction_matrices(distances, **{name: physical[name] for name in (
            "q", "electron_charge", "epsilon_b", "u0",
        )})
        energies, vectors = torch.linalg.eigh(h)
        order = torch.argsort(energies.abs(), descending=True)
        return susceptibility_from_eigensystem(
            energies[order], vectors[:, order], self.frequency,
            **{name: physical[name] for name in (
                "gamma", "fermi_level", "boltzmann_constant", "temperature",
            )},
        ).numpy()

    def between_signatures(self, left, right):
        """FastMap distance_fn callback: complex signatures -> real Frobenius norm."""
        clock = time.perf_counter()
        left, right = np.asarray(left), np.asarray(right)
        shape = (self.problem.n_points, self.problem.n_points)
        if left.shape != shape or right.shape != shape:
            raise ValueError(f"susceptibility signatures must both have shape {shape}")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("susceptibility signatures must be finite")
        distance = float(np.linalg.norm(left - right, ord="fro"))
        self._record_distance_time(time.perf_counter() - clock)
        if not math.isfinite(distance):
            raise ValueError("susceptibility distance is nonfinite")
        return distance

    def settings(self):
        return {"type": "susceptibility", "kind": "complex_frobenius", "frequency": self.frequency,
                "reference_frequency": self.frequency, "ordering": "sorted_occupied_site_ids"}


class DownsampledSpectrumDistance(_CachedGridDistance):
    """RMSE between raw FirstEELS vectors at a fixed subset of original indices."""

    def __init__(self, problem: PlasmonProblem, *, fraction=0.1):
        super().__init__(problem)
        if isinstance(fraction, bool) or not isinstance(fraction, Real) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("distance fraction must be a finite number in (0, 1]")
        self.fraction = float(fraction)
        total = len(self.problem.frequencies)
        # Decimal avoids ceil(100 * 0.07) accidentally becoming eight samples.
        count = max(1, int((Decimal(str(self.fraction)) * total).to_integral_value(rounding=ROUND_CEILING)))
        indices = np.rint(np.linspace(0, total - 1, count)).astype(np.int64)
        self.frequency_indices = tuple(int(index) for index in indices)
        self.frequencies = tuple(self.problem.frequencies[index] for index in indices)

    def _compute_signature(self, key):
        # Passing only the selected frequencies avoids computing and then
        # discarding the full spectrum. Shared V/H/eigensystem are built once.
        result = forward_pass(self.codec.decode(key).reshape(self.problem.n_dimensions, self.problem.n_points),
                              self.frequencies, **self.problem.physical)
        return np.array([row.first_eels for row in result.frequency_results], dtype=np.float64)

    def between_signatures(self, left, right):
        clock = time.perf_counter()
        if np.iscomplexobj(left) or np.iscomplexobj(right):
            raise ValueError("sampled spectrum signatures must be real")
        left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        shape = (len(self.frequencies),)
        if left.shape != shape or right.shape != shape:
            raise ValueError(f"sampled spectrum signatures must both have shape {shape}")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("sampled spectrum signatures must be finite")
        distance = float(np.linalg.norm(left - right) / math.sqrt(len(self.frequencies)))
        self._record_distance_time(time.perf_counter() - clock)
        if not math.isfinite(distance):
            raise ValueError("sampled spectrum distance is nonfinite")
        return distance

    def settings(self):
        return {
            "type": "downsampled_spectrum", "kind": "rmse", "fraction": self.fraction,
            "selection": "uniform_original_indices_with_endpoints",
            "index_rounding": "nearest_ties_to_even", "amplitude_normalization": "none",
            "total_frequencies": len(self.problem.frequencies), "sampled_frequency_count": len(self.frequencies),
            "frequency_indices": list(self.frequency_indices), "frequencies": list(self.frequencies),
        }

    def diagnostics(self):
        return {**super().diagnostics(),
                "completed_sampled_frequency_evaluations": self.signature_evaluations * len(self.frequencies)}


def make_distance(problem, config=None, *, frequency=None):
    """Select the signature type; preserve the original solver.frequency API."""
    if config is not None and not isinstance(config, dict):
        raise ValueError("solver.distance must be an object")
    config = dict(config) if config is not None else {"type": "susceptibility"}
    kind = config.pop("type", "susceptibility")
    if kind == "susceptibility":
        if set(config) - {"frequency"}:
            raise ValueError("susceptibility distance accepts only type and frequency")
        if frequency is not None and "frequency" in config:
            raise ValueError("specify the reference frequency in only one place")
        return SusceptibilityDistance(problem, frequency=config.get("frequency", frequency))
    if kind == "downsampled_spectrum":
        if frequency is not None or set(config) - {"fraction"}:
            raise ValueError("downsampled_spectrum distance accepts only type and fraction")
        return DownsampledSpectrumDistance(problem, fraction=config.get("fraction", 0.1))
    from descriptor_distances import DESCRIPTOR_TYPES, DescriptorDistance
    if kind in DESCRIPTOR_TYPES:
        allowed = {"weighting", "bins"} if kind == "compressed_casida" else {"weighting"}
        if frequency is not None or set(config) - allowed:
            raise ValueError(f"{kind} distance accepts only type and {sorted(allowed)}")
        return DescriptorDistance(problem, kind=kind, **config)
    raise ValueError(f"unknown distance type: {kind!r}")
