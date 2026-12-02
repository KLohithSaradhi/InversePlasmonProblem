"""Peak assignment objective; spectrum MSE is recorded separately for analysis."""
from __future__ import annotations

import math
from numbers import Real

import numpy as np


PEAK_DEFAULTS = {
    "type": "peaks", "prominence_fraction": 0.05, "minimum_prominence": 1e-8,
    "top_k": None, "frequency_weight": 1.0, "height_weight": 0.2, "width_weight": 0.05,
    "missing_penalty": 1.0, "extra_penalty": 0.25, "frequency_tolerance": None,
}


def normalize_objective(config=None):
    if config is None:
        return {"type": "mse"}
    if not isinstance(config, dict):
        raise ValueError("objective must be an object")
    kind = config.get("type", "mse")
    if kind == "mse" and set(config) <= {"type"}:
        return {"type": "mse"}
    if kind != "peaks" or set(config) - set(PEAK_DEFAULTS):
        raise ValueError("unknown objective type or settings")
    result = {**PEAK_DEFAULTS, **config}
    for key in ("prominence_fraction", "minimum_prominence", "frequency_weight", "height_weight",
                "width_weight", "missing_penalty", "extra_penalty", "frequency_tolerance"):
        value = result[key]
        if key == "frequency_tolerance" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        result[key] = float(value)
    if not 0 < result["prominence_fraction"] <= 1:
        raise ValueError("prominence_fraction must be in (0,1]")
    if result["frequency_weight"] <= 0 or result["missing_penalty"] <= 0 or result["extra_penalty"] <= 0:
        raise ValueError("frequency_weight and missing/extra penalties must be positive")
    k = result["top_k"]
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError("top_k must be a positive integer or null")
    return result


class PeakObjective:
    """Hungarian assignment with explicit unmatched peaks and fixed normalization.

    Position error is divided by the frequency span, height error by the target
    maximum, and width error by max(target width, candidate width, grid spacing).
    All costs are divided by max(1, target peak count), never candidate count.
    Padding with zero admits one-sided endpoint peaks instead of losing them.
    """
    def __init__(self, frequencies, target, config=None, *, gamma=0.01):
        from scipy.optimize import linear_sum_assignment
        from scipy.signal import find_peaks, peak_widths
        self._assignment = linear_sum_assignment
        self._find_peaks, self._peak_widths = find_peaks, peak_widths
        self.config = normalize_objective(config or {"type": "peaks"})
        f, target = np.asarray(frequencies, dtype=float), np.asarray(target, dtype=float)
        if f.ndim != 1 or f.shape != target.shape or len(f) < 3 or not np.isfinite(f).all() or not np.isfinite(target).all():
            raise ValueError("peak objective needs at least three finite frequency/spectrum pairs")
        self.order = np.argsort(f)
        self.frequencies, self.target = f[self.order], target[self.order]
        if np.any(np.diff(self.frequencies) <= 0):
            raise ValueError("peak objective frequencies must be distinct")
        self.span = float(np.ptp(f))
        self.spacing = float(np.min(np.diff(self.frequencies)))
        self.height_scale = max(float(np.max(np.abs(target))), self.config["minimum_prominence"], 1e-15)
        self.threshold = max(self.config["minimum_prominence"], self.config["prominence_fraction"] * max(0., float(target.max())))
        self.tolerance = self.config["frequency_tolerance"]
        if self.tolerance is None:
            self.tolerance = max(2 * gamma, 2 * self.spacing)
        self.target_peaks = self.extract(self.target)

    def settings(self):
        return {**self.config, "resolved_frequency_tolerance": self.tolerance,
                "resolved_prominence_threshold": self.threshold, "normalization": "fixed_target_peak_count",
                "candidate_threshold": "same_absolute_threshold_as_target", "endpoints": "zero_padded_one_sided",
                "frequency_scale": self.span, "height_scale": self.height_scale,
                "spectrum_mse_weight": 0.0}

    def extract(self, spectrum):
        y = np.asarray(spectrum, dtype=float)
        padded = np.r_[0., y, 0.]
        indices, properties = self._find_peaks(padded, prominence=self.threshold)
        keep = (indices > 0) & (indices <= len(y)) & (padded[indices] > 0)
        indices = indices[keep]
        prominence = properties["prominences"][keep]
        if self.config["top_k"] is not None and len(indices) > self.config["top_k"]:
            select = np.argsort(-prominence, kind="stable")[:self.config["top_k"]]
            indices, prominence = indices[select], prominence[select]
        if not len(indices):
            return []
        _, _, left, right = self._peak_widths(padded, indices, rel_height=.5)
        extended_f = np.r_[self.frequencies[0] - (self.frequencies[1]-self.frequencies[0]),
                           self.frequencies, self.frequencies[-1] + (self.frequencies[-1]-self.frequencies[-2])]
        widths = np.interp(right, np.arange(len(extended_f)), extended_f) - np.interp(left, np.arange(len(extended_f)), extended_f)
        peaks = [{"frequency": float(self.frequencies[i-1]), "height": float(padded[i]),
                  "width": float(w), "prominence": float(p), "endpoint": bool(i in (1, len(y)))}
                 for i, w, p in zip(indices, widths, prominence)]
        return sorted(peaks, key=lambda p: p["frequency"])

    def __call__(self, spectrum):
        y = np.asarray(spectrum, dtype=float)
        if y.shape != self.target.shape or not np.isfinite(y).all():
            raise ValueError("candidate spectrum must match the finite target shape")
        candidates = self.extract(y[self.order])
        targets = self.target_peaks
        nt, nc = len(targets), len(candidates)
        normalization = max(1, nt)
        a = np.array([[p[k] for k in ("frequency", "height", "width")] for p in targets]).reshape(nt, 3)
        b = np.array([[p[k] for k in ("frequency", "height", "width")] for p in candidates]).reshape(nc, 3)
        frequency = np.abs(a[:, None, 0]-b[None, :, 0]) / self.span
        height = np.abs(a[:, None, 1]-b[None, :, 1]) / self.height_scale
        width = np.abs(a[:, None, 2]-b[None, :, 2]) / np.maximum(np.maximum(a[:, None, 2], b[None, :, 2]), self.spacing)
        pair = (self.config["frequency_weight"] * frequency + self.config["height_weight"] * height
                + self.config["width_weight"] * width)
        cost = np.block([[pair, np.full((nt, nt), self.config["missing_penalty"])],
                         [np.full((nc, nc), self.config["extra_penalty"]), np.zeros((nc, nt))]])
        rows, cols = self._assignment(cost)
        selected = (rows < nt) & (cols < nc)
        ti, ci = rows[selected], cols[selected]
        frequency_loss = float(self.config["frequency_weight"] * frequency[ti, ci].sum() / normalization)
        height_loss = float(self.config["height_weight"] * height[ti, ci].sum() / normalization)
        width_loss = float(self.config["width_weight"] * width[ti, ci].sum() / normalization)
        missed, extra = nt-len(ti), nc-len(ci)
        missing_loss = self.config["missing_penalty"] * missed / normalization
        extra_loss = self.config["extra_penalty"] * extra / normalization
        errors = np.abs(a[ti, 0]-b[ci, 0])
        close = int(np.sum(errors <= self.tolerance))
        loss = frequency_loss + height_loss + width_loss + missing_loss + extra_loss
        if not math.isfinite(loss):
            raise ValueError("peak objective is nonfinite")
        return {
            "objective": loss, "objective_type": "peaks", "peak_frequency_loss": frequency_loss,
            "peak_height_loss": height_loss, "peak_width_loss": width_loss,
            "missing_peak_penalty": missing_loss, "extra_peak_penalty": extra_loss,
            "target_peak_count": nt, "candidate_peak_count": nc,
            "unmatched_target_peaks": missed, "unmatched_candidate_peaks": extra,
            "matched_peaks_within_tolerance": close,
            "peak_recall": close/nt if nt else float(nc == 0),
            "peak_precision": close/nc if nc else float(nt == 0),
            "mean_assigned_frequency_error": float(errors.mean()) if len(errors) else None,
            "target_peaks": targets, "candidate_peaks": candidates,
            "assignments": [{"target": int(i), "candidate": int(j), "frequency_error": float(error)}
                            for i, j, error in zip(ti, ci, errors)],
        }
