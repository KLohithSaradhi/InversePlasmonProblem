"""Cached normalized Wasserstein distances for RPA descriptor distributions."""
from __future__ import annotations

import math
import time

import numpy as np

from distances import _CachedGridDistance
from instrumentation import computation_event
from descriptors import descriptor, transition_system


DESCRIPTOR_TYPES = ("casida", "compressed_casida", "fsum", "bare_transitions", "coulomb_eigenvalues")


def wasserstein_1d(left, right):
    """W1 between finite (value, nonnegative mass) rows, each normalized to one.

    Supports unequal atom counts without scipy in the solver dependency path.
    """
    arrays = []
    for value in (left, right):
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError("distribution signatures must be real")
        a = np.asarray(raw, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all():
            raise ValueError("distribution signatures require finite nonempty (n,2) arrays")
        if np.any(a[:, 1] < 0) or not np.any(a[:, 1] > 0):
            raise ValueError("distribution masses must be nonnegative with positive total")
        a = a[np.argsort(a[:, 0])]
        # Scaling first avoids overflow in a sum of otherwise finite masses.
        mass = a[:, 1] / a[:, 1].max()
        arrays.append((a[:, 0], np.concatenate(([0.0], np.cumsum(mass / mass.sum())))))
    (x, cx), (y, cy) = arrays
    points = np.sort(np.concatenate((x, y)))
    fx = cx[np.searchsorted(x, points[:-1], side="right")]
    fy = cy[np.searchsorted(y, points[:-1], side="right")]
    result = float(np.sum(np.diff(points) * np.abs(fx - fy)))
    if not math.isfinite(result):
        raise ValueError("Wasserstein distance is nonfinite")
    return result


class DescriptorDistance(_CachedGridDistance):
    def __init__(self, problem, *, kind, bins=3, weighting="uniform"):
        super().__init__(problem)
        if kind not in DESCRIPTOR_TYPES:
            raise ValueError(f"unknown descriptor type {kind!r}")
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise ValueError("bins must be a positive integer")
        if weighting not in ("uniform", "charge_norm"):
            raise ValueError("weighting must be uniform or charge_norm")
        if kind == "coulomb_eigenvalues" and weighting != "uniform":
            raise ValueError("coulomb_eigenvalues supports uniform weighting")
        self.kind, self.bins, self.weighting = kind, bins, weighting
        self.mode_diagnostics = []

    def _compute_signature(self, key):
        positions = self.codec.decode(key).reshape(self.problem.n_dimensions, self.problem.n_points)
        system = transition_system(positions, self.problem.physical,
                                   transitions=self.kind != "coulomb_eigenvalues")
        try:
            result, info = descriptor(system, self.kind, bins=self.bins, weighting=self.weighting)
        except ValueError as exc:
            self.mode_diagnostics.append({"sites": list(key), "status": "failed", "error": str(exc),
                                          **getattr(exc, "diagnostics", {})})
            computation_event("descriptor_modes", **self.mode_diagnostics[-1])
            raise
        self.mode_diagnostics.append({"sites": list(key), "status": "complete", **info,
                                      "construction_timing_seconds": system["timing_seconds"]})
        computation_event("descriptor_modes", **self.mode_diagnostics[-1])
        return result

    def between_signatures(self, left, right):
        clock = time.perf_counter()
        try:
            return wasserstein_1d(left, right)
        finally:
            self._record_distance_time(time.perf_counter() - clock)

    def settings(self):
        result = {"type": self.kind, "kind": "normalized_wasserstein_1d", "weighting": self.weighting,
                  "occupations": "forward_model_fermi_function", "stability_rtol": 1e-10,
                  "ordering": "frequency", "amplitude_normalization": "unit_total_mass"}
        if self.kind == "compressed_casida":
            result.update(bins=self.bins, binning="linear_transition_energy",
                          bin_frequency="B_norm_weighted_rms", compression_rank_rtol=1e-12)
        return result

    def diagnostics(self):
        return {**super().diagnostics(), "mode_diagnostics": self.mode_diagnostics}
