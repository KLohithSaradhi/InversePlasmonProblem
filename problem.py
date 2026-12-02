"""Geometry, sampling, and objectives shared by plasmon experiments/solvers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import json

import numpy as np
import torch

from forward import _as_float64_tensor, forward_pass, generate_frequencies


PHYSICAL_KEYS = (
    "q", "electron_charge", "epsilon_b", "u0", "gamma", "fermi_level",
    "boltzmann_constant", "temperature",
)


@dataclass
class PlasmonProblem:
    n_points: int
    n_dimensions: int
    bounds: tuple[float, ...]
    frequencies: tuple[float, ...]
    physical: dict[str, float]
    grid_spacing: float | None = None
    target_spectrum: tuple[float, ...] | None = None
    objective: dict | None = None
    spectrum_backend: str = "reference"

    def __post_init__(self):
        if self.spectrum_backend not in ("reference", "paired"):
            raise ValueError("spectrum_backend must be reference or paired")
        from objectives import normalize_objective
        if self.objective is not None:
            self.objective = normalize_objective(self.objective)
        self._peak_objective = None
        self._objective_identity = None
        self._last_evaluation_metrics = None
        self._last_evaluation_candidate = None
        for name in ("n_points", "n_dimensions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        bounds = _as_float64_tensor(self.bounds, "bounds")
        if bounds.shape != (self.n_dimensions,) or bool((bounds < 0).any()):
            raise ValueError("bounds must have one nonnegative length per dimension")
        if self.n_points > 1 and not bool((bounds > 0).any()):
            raise ValueError("multiple particles require at least one positive bound")
        frequencies = _as_float64_tensor(self.frequencies, "frequencies")
        if frequencies.ndim != 1 or frequencies.numel() == 0 or bool((frequencies < 0).any()):
            raise ValueError("frequencies must be a nonempty nonnegative vector")
        if set(self.physical) != set(PHYSICAL_KEYS):
            raise ValueError(f"physical must contain exactly {PHYSICAL_KEYS}")
        physical = {name: float(self.physical[name]) for name in PHYSICAL_KEYS}
        if not all(math.isfinite(value) for value in physical.values()):
            raise ValueError("physical parameters must be finite")
        for name in set(PHYSICAL_KEYS) - {"q", "fermi_level"}:
            if physical[name] < 0:
                raise ValueError(f"{name} must be nonnegative")
        if physical["epsilon_b"] <= 0:
            raise ValueError("epsilon_b must be positive")
        self.bounds = tuple(bounds.tolist())
        self.frequencies = tuple(frequencies.tolist())
        self.physical = physical
        if self.spectrum_backend == "paired" and physical["gamma"] <= 0:
            raise ValueError("the paired spectrum backend requires positive gamma")
        if self.grid_spacing is not None:
            if isinstance(self.grid_spacing, bool):
                raise ValueError("grid_spacing must be finite and positive")
            self.grid_spacing = float(self.grid_spacing)
            if not math.isfinite(self.grid_spacing) or self.grid_spacing <= 0:
                raise ValueError("grid_spacing must be finite and positive")
            if self.n_grid_sites < self.n_points:
                raise ValueError(f"grid has only {self.n_grid_sites} sites for {self.n_points} particles")
        if self.target_spectrum is not None:
            target = _as_float64_tensor(self.target_spectrum, "target_spectrum")
            if target.shape != frequencies.shape:
                raise ValueError("target_spectrum must have one entry per frequency")
            self.target_spectrum = tuple(target.tolist())

    @property
    def dimension(self):
        return self.n_dimensions * self.n_points

    @property
    def grid_shape(self):
        if self.grid_spacing is None:
            raise ValueError("this problem has no grid")
        # Include a boundary site when B/spacing is an integer up to one ULP.
        return tuple(math.floor(math.nextafter(bound / self.grid_spacing, math.inf)) + 1 for bound in self.bounds)

    @property
    def n_grid_sites(self):
        return math.prod(self.grid_shape)

    def to_config(self):
        result = {
            "n_points": self.n_points, "n_dimensions": self.n_dimensions,
            "bounds": list(self.bounds), "frequencies": list(self.frequencies),
            "physical": dict(self.physical), "grid_spacing": self.grid_spacing,
        }
        if self.target_spectrum is not None:
            result["target_spectrum"] = list(self.target_spectrum)
        if self.objective is not None:
            result["objective"] = dict(self.objective)
        if self.spectrum_backend != "reference":
            result["spectrum_backend"] = self.spectrum_backend
        return result

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        if "frequencies" not in config:
            config["frequencies"] = generate_frequencies(
                config.pop("frequency_range"), config.pop("frequency_resolution"),
            ).tolist()
        else:
            config.pop("frequency_range", None)
            config.pop("frequency_resolution", None)
        return cls(**config)

    def coordinates(self, candidate):
        positions = _as_float64_tensor(candidate, "candidate")
        if positions.shape == (self.dimension,):
            positions = positions.reshape(self.n_dimensions, self.n_points)
        if positions.shape != (self.n_dimensions, self.n_points):
            raise ValueError("candidate must be flat or have shape n_dimensions x n_points")
        bounds = torch.tensor(self.bounds, dtype=torch.float64)[:, None]
        tolerance = 16 * torch.finfo(torch.float64).eps * max(1.0, *self.bounds)
        if bool(((positions < -tolerance) | (positions > bounds + tolerance)).any()):
            raise ValueError("candidate lies outside bounds")
        if bool((torch.pdist(positions.T) == 0).any()):
            raise ValueError("only one particle may occupy each position")
        if self.grid_spacing is not None:
            fractional = positions / self.grid_spacing
            rounded = fractional.round()
            if not bool(torch.isclose(fractional, rounded, rtol=0, atol=1e-9).all()):
                raise ValueError("candidate positions must lie on grid intersections")
            indices = rounded.to(torch.int64)
            if any(bool(((indices[axis] < 0) | (indices[axis] >= size)).any()) for axis, size in enumerate(self.grid_shape)):
                raise ValueError("candidate grid site lies outside bounds")
            if torch.unique(indices.T, dim=0).shape[0] != self.n_points:
                raise ValueError("only one particle may occupy each grid intersection")
        return positions

    def sample(self, seed, max_attempts=10000):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        rng = np.random.default_rng(seed)
        if self.grid_spacing is not None:
            sites = rng.choice(self.n_grid_sites, size=self.n_points, replace=False)
            positions = np.array(np.unravel_index(sites, self.grid_shape), dtype=np.float64)
            positions *= self.grid_spacing
            return self.coordinates(positions).numpy().reshape(-1)
        for _ in range(max_attempts):
            positions = rng.random((self.n_dimensions, self.n_points)) * np.asarray(self.bounds)[:, None]
            if np.unique(positions.T, axis=0).shape[0] == self.n_points:
                return self.coordinates(positions).numpy().reshape(-1)
        raise ValueError("failed to sample distinct positions within max_attempts")

    def forward(self, candidate):
        return forward_pass(self.coordinates(candidate), self.frequencies, **self.physical)

    def spectrum(self, candidate):
        if self.spectrum_backend == "paired":
            from paired_response import PairedResponse
            with torch.no_grad():
                response = PairedResponse(self.coordinates(candidate), self.physical)
                spectrum = np.array([response.first_eels(f)[0] for f in self.frequencies], dtype=np.float64)
            if not np.isfinite(spectrum).all():
                raise ValueError("forward spectrum contains nonfinite values")
            return spectrum
        # Full forward results retain three complex N x N matrices per
        # frequency. Spectrum-only callers can release these intermediates in
        # bounded chunks while preserving every original frequency/formula.
        matrix_bytes_per_frequency = 3 * self.n_points**2 * 16
        chunk_size = max(1, (32 * 1024**2) // matrix_bytes_per_frequency)
        with torch.no_grad():
            if len(self.frequencies) <= chunk_size:
                result = self.forward(candidate)
                spectrum = np.array([item.first_eels for item in result.frequency_results], dtype=np.float64)
            else:
                positions = self.coordinates(candidate)
                spectrum = np.empty(len(self.frequencies), dtype=np.float64)
                for start in range(0, len(self.frequencies), chunk_size):
                    frequencies = self.frequencies[start:start+chunk_size]
                    result = forward_pass(positions, frequencies, **self.physical)
                    spectrum[start:start+len(frequencies)] = [item.first_eels for item in result.frequency_results]
                    del result
        if not np.isfinite(spectrum).all():
            raise ValueError("forward spectrum contains nonfinite values")
        return spectrum

    def objective_settings(self):
        from objectives import normalize_objective
        settings = normalize_objective(self.objective)
        if settings["type"] == "peaks" and self.target_spectrum is not None:
            return self._get_peak_objective().settings()
        return settings

    def _get_peak_objective(self):
        from objectives import PeakObjective
        identity = (id(self.target_spectrum), json.dumps(self.objective, sort_keys=True), self.physical["gamma"])
        if self._objective_identity != identity:
            self._peak_objective = PeakObjective(self.frequencies, self.target_spectrum, self.objective,
                                                 gamma=self.physical["gamma"])
            self._objective_identity = identity
        return self._peak_objective

    def score_spectrum(self, spectrum):
        if self.target_spectrum is None:
            raise ValueError("set target_spectrum before scalar objective evaluation")
        spectrum = np.asarray(spectrum, dtype=float)
        target = np.asarray(self.target_spectrum)
        if spectrum.shape != target.shape or not np.isfinite(spectrum).all():
            raise ValueError("spectrum must be finite and match target shape")
        mse = float(np.mean((spectrum-target)**2))
        if not math.isfinite(mse):
            raise ValueError("spectrum MSE is nonfinite")
        active = self.objective_settings()["type"]
        metrics = self._get_peak_objective()(spectrum) if active == "peaks" else {"objective": mse, "objective_type": "mse"}
        return {**metrics, "spectrum_mse": mse, "spectrum_rmse": math.sqrt(mse)}

    def evaluate_metrics(self, candidate):
        return self.score_spectrum(self.spectrum(candidate))

    def evaluate(self, candidate):
        metrics = self.evaluate_metrics(candidate)
        self._last_evaluation_metrics = metrics
        self._last_evaluation_candidate = self.coordinates(candidate).numpy().copy()
        return metrics["objective"]
