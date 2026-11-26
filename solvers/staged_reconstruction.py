#!/usr/bin/env python3
"""Experimental replacement-and-reconstruction inverse plasmon solver.

Each sweep fits intermediates backward using separate gradient optimizations.
Only a fresh forward spectrum from candidate coordinates can accept a sweep.
There is no direct spectrum-to-coordinate gradient update or repulsive force.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

from problems.plasmon.forward import (
    _as_float64_tensor, first_eels_tensor, forward_pass, generate_frequencies,
    generate_random_positions, interaction_matrices, result_to_dict,
    susceptibility_from_eigensystem,
)


PHYSICAL_KEYS = (
    "q", "electron_charge", "epsilon_b", "u0", "gamma", "fermi_level",
    "boltzmann_constant", "temperature",
)
STAGES = ("eigenvalues", "dielectric", "coulomb_response", "distances", "positions")


@dataclass
class InverseSettings:
    max_iterations: int = 20
    inner_steps: int = 100
    stage_steps: dict[str, int] = field(default_factory=dict)
    learning_rate: float = 0.01
    delta_divisor: float = 10.0
    proximity_weight: float = 1e-4
    spectrum_rmse_tolerance: float = 1e-5
    backtracking_steps: int = 8
    gradient_clip: float = 10.0
    save_intermediates: bool = False

    def __post_init__(self):
        if not isinstance(self.save_intermediates, bool):
            raise ValueError("save_intermediates must be a boolean")
        for name in ("max_iterations", "inner_steps", "backtracking_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.stage_steps, dict) or set(self.stage_steps) - set(STAGES):
            raise ValueError(f"stage_steps keys must be drawn from {STAGES}")
        for name, count in self.stage_steps.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"stage_steps.{name} must be a positive integer")
        for name in ("learning_rate", "gradient_clip", "delta_divisor"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.delta_divisor < 1:
            raise ValueError("delta_divisor must be at least 1")
        for name in ("proximity_weight", "spectrum_rmse_tolerance"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


def _mse(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (actual - target).abs().square().mean()


def _relative_mse(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Zero targets use absolute error; tiny nonzero targets still get a finite scale.
    scale = target.abs().square().mean().detach()
    scale = torch.where(scale == 0, torch.ones_like(scale), scale.clamp_min(1e-24))
    return _mse(actual, target) / scale


def _ordered_eigenvalues(matrix: torch.Tensor) -> torch.Tensor:
    values = torch.linalg.eigvals(matrix)
    order = torch.argsort(values.abs(), dim=-1, descending=True)
    return torch.gather(values, -1, order)


def _spectrum(result) -> torch.Tensor:
    return torch.tensor(
        [item.first_eels for item in result.frequency_results], dtype=torch.float64,
    )


def _fit(
    name: str, initial: list[torch.Tensor],
    loss_function: Callable[..., torch.Tensor], settings: InverseSettings,
    *, log_parameters: tuple[int, ...] = (),
) -> tuple[list[torch.Tensor], dict]:
    """Fit normalized changes, retain the best finite state, and report failures."""
    bases = [value.detach().clone() for value in initial]
    scales = [value.abs().square().mean().sqrt().clamp_min(1e-12) for value in bases]
    # log(1) = 0 must still permit finite multiplicative changes to distances
    # or interactions. This is a parameter scale, not a physical distance floor.
    for index in log_parameters:
        scales[index] = scales[index].clamp_min(1.0)
    changes = [torch.zeros_like(value, requires_grad=True) for value in bases]
    optimizer = torch.optim.Adam(changes, lr=settings.learning_rate)
    best = [value.clone() for value in bases]
    with torch.no_grad():
        initial_loss = float(loss_function(*bases))
    if not math.isfinite(initial_loss):
        raise ValueError(f"{name}: initial loss is nonfinite")
    best_total, best_data = initial_loss, initial_loss
    reason, completed = "steps_exhausted", 0
    for step in range(settings.stage_steps.get(name, settings.inner_steps) + 1):
        optimizer.zero_grad()
        values = [base + scale * change for base, scale, change in zip(bases, scales, changes)]
        try:
            data_loss = loss_function(*values)
            proximity = sum(change.abs().square().mean() for change in changes)
            total = data_loss + settings.proximity_weight * proximity
            if not bool(torch.isfinite(total)):
                reason = "nonfinite_loss"
                break
            score = float(total.detach())
            if score < best_total:
                best_total, best_data = score, float(data_loss.detach())
                best = [value.detach().clone() for value in values]
            if step == settings.stage_steps.get(name, settings.inner_steps):
                break
            total.backward()
            if any(value.grad is None or not bool(torch.isfinite(value.grad).all()) for value in changes):
                reason = "nonfinite_or_missing_gradient"
                break
            torch.nn.utils.clip_grad_norm_(changes, settings.gradient_clip)
            optimizer.step()
            completed += 1
        except (ValueError, RuntimeError) as exc:
            reason = f"numerical_failure: {exc}"
            break
    return best, {
        "stage": name, "initial_loss": initial_loss, "final_loss": best_data,
        "regularized_loss": best_total, "steps": completed, "termination": reason,
    }


def reconstruct_sweep(current, temporary_target, physical, settings, bounds=None):
    """Propagate a replacement spectrum back through five local fitting stages.

    Distance variables enforce V/H coupling but not Euclidean embeddability;
    the final coordinate stage tests that additional restriction explicitly.
    """
    frequencies = current.frequencies.tolist()
    n = current.positions.shape[1]
    identity = torch.eye(n, dtype=torch.complex128)
    centering = identity - torch.ones((n, n), dtype=torch.complex128) / n
    old_values = torch.stack([v.dielectric_eigenvalues for v in current.frequency_results])
    old_epsilon = torch.stack([v.dielectric_matrix for v in current.frequency_results])
    old_chi = torch.stack([v.susceptibility for v in current.frequency_results])
    reports = []

    def snapshot(report, **tensors):
        if settings.save_intermediates:
            from problems.plasmon.forward import _tensor_to_json
            report["reconstructed"] = {name: _tensor_to_json(value) for name, value in tensors.items()}

    fitted, report = _fit(
        "eigenvalues", [old_values],
        lambda z: _relative_mse(first_eels_tensor(z), temporary_target), settings,
    )
    desired_values = fitted[0]
    # Keep labels consistent with the forward solver's magnitude ordering.
    desired_values = torch.gather(
        desired_values, -1, torch.argsort(desired_values.abs(), dim=-1, descending=True),
    )
    snapshot(report, dielectric_eigenvalues=desired_values)
    reports.append(report)

    def dielectric(raw):
        # chi @ 1 = 0 implies epsilon @ 1 = 1 in this forward model.
        return identity + (raw - identity) @ centering

    fitted, report = _fit(
        "dielectric", [old_epsilon],
        lambda raw: _relative_mse(_ordered_eigenvalues(dielectric(raw)), desired_values),
        settings,
    )
    desired_epsilon = dielectric(fitted[0]).detach()
    snapshot(report, dielectric_matrix=desired_epsilon)
    reports.append(report)

    upper = torch.triu_indices(n, n, offset=1)
    onsite = physical["u0"] / physical["epsilon_b"]

    def symmetric_pairs(pairs):
        matrix = torch.zeros((n, n), dtype=pairs.dtype)
        matrix[upper[0], upper[1]] = pairs
        return matrix + matrix.T

    old_coulomb = current.coulomb_matrix[upper[0], upper[1]]

    def coulomb_from_log(raw):
        # With zero charge, V has no off-diagonal geometry dependence.
        pairs = raw.exp() if physical["electron_charge"] != 0 else raw * 0
        return symmetric_pairs(pairs) + torch.eye(n, dtype=torch.float64) * onsite

    def susceptibility(raw):
        symmetric = (raw + raw.transpose(-1, -2)) / 2
        return centering @ symmetric @ centering

    initial_log_coulomb = old_coulomb.log() if physical["electron_charge"] != 0 else old_coulomb
    fitted, report = _fit(
        "coulomb_response", [initial_log_coulomb, old_chi],
        lambda raw_v, raw_chi: _relative_mse(
            identity - coulomb_from_log(raw_v).to(torch.complex128) @ susceptibility(raw_chi),
            desired_epsilon,
        ), settings, log_parameters=(0,),
    )
    desired_coulomb = coulomb_from_log(fitted[0]).detach()
    desired_chi = susceptibility(fitted[1]).detach()
    snapshot(report, coulomb_matrix=desired_coulomb, susceptibility=desired_chi)
    reports.append(report)

    response_parameters = {name: physical[name] for name in (
        "gamma", "fermi_level", "boltzmann_constant", "temperature",
    )}
    interaction_parameters = {name: physical[name] for name in (
        "q", "electron_charge", "epsilon_b", "u0",
    )}

    def matrices_from_log_distances(raw):
        distances = symmetric_pairs(raw.exp())
        v, h = interaction_matrices(distances, **interaction_parameters)
        return distances, v, h

    def distance_loss(raw):
        _, v, h = matrices_from_log_distances(raw)
        energies, vectors = torch.linalg.eigh(h)
        chi = torch.stack([
            susceptibility_from_eigensystem(energies, vectors, omega, **response_parameters)
            for omega in frequencies
        ])
        return _relative_mse(v, desired_coulomb) + _relative_mse(chi, desired_chi)

    old_distances = torch.cdist(current.positions.T, current.positions.T)
    fitted, report = _fit(
        "distances", [old_distances[upper[0], upper[1]].log()], distance_loss, settings,
        log_parameters=(0,),
    )
    desired_distances, desired_v, desired_h = matrices_from_log_distances(fitted[0])
    snapshot(report, distances=desired_distances, coulomb_matrix=desired_v, hamiltonian=desired_h)
    reports.append(report)

    def project_positions(raw):
        if bounds is None:
            return raw
        return torch.minimum(raw.clamp_min(0), bounds[:, None])

    def position_loss(raw):
        distances = torch.cdist(project_positions(raw).T, project_positions(raw).T)
        return _relative_mse(
            distances[upper[0], upper[1]], desired_distances[upper[0], upper[1]],
        )

    fitted, report = _fit("positions", [current.positions], position_loss, settings)
    candidate = project_positions(fitted[0]).detach()
    snapshot(report, positions=candidate)
    reports.append(report)
    with torch.no_grad():
        actual_distances = torch.cdist(candidate.T, candidate.T)
        actual_v, actual_h = interaction_matrices(actual_distances, **interaction_parameters)
        consistency = {
            "distance_mse": float(_mse(actual_distances, desired_distances)),
            "coulomb_mse": float(_mse(actual_v, desired_v)),
            "hamiltonian_mse": float(_mse(actual_h, desired_h)),
        }
    return candidate, reports, consistency


def inverse_pass(
    target_spectrum, frequencies, *, n_points: int, n_dimensions: int,
    physical: dict, bounds=None, random_seed: int = 42, initial_positions=None,
    settings: InverseSettings | None = None,
) -> dict:
    """Run reverse sweeps; return only configurations verified by forward_pass.

    bounds, if supplied, constrain every accepted coordinate. Without bounds,
    initialization uses a unit box and later sweeps may move outside it.
    """
    settings = settings or InverseSettings()
    target = _as_float64_tensor(target_spectrum, "target_spectrum")
    frequencies = _as_float64_tensor(frequencies, "frequencies")
    if target.ndim != 1 or target.numel() == 0 or target.shape != frequencies.shape:
        raise ValueError("target_spectrum must have one value per frequency")
    missing = set(PHYSICAL_KEYS) - set(physical)
    if missing:
        raise ValueError(f"missing physical parameters: {sorted(missing)}")
    physical = {key: float(physical[key]) for key in PHYSICAL_KEYS}
    # Also validates the configurable count, dimension, bounds, and seed.
    positions = generate_random_positions(n_points, n_dimensions, bounds, random_seed)
    bound_tensor = None if bounds is None else _as_float64_tensor(bounds, "bounds")
    if initial_positions is not None:
        positions = _as_float64_tensor(initial_positions, "initial_positions")
        if positions.shape != (n_dimensions, n_points):
            raise ValueError("initial_positions must have shape n_dimensions x n_points")
    if bound_tensor is not None and bool(((positions < 0) | (positions > bound_tensor[:, None])).any()):
        raise ValueError("initial_positions must lie inside bounds")
    with torch.no_grad():
        current = forward_pass(positions, frequencies, **physical)
    initial_positions_saved = current.positions.tolist()
    initial_spectrum = _spectrum(current).tolist()
    error = float(_mse(_spectrum(current), target))
    if not math.isfinite(error):
        raise ValueError("initial spectrum error is nonfinite")
    initial_error, history = error, []
    status = "converged" if math.sqrt(error) <= settings.spectrum_rmse_tolerance else "max_iterations"

    for iteration in range(settings.max_iterations):
        if status == "converged":
            break
        current_spectrum = _spectrum(current)
        temporary = (current_spectrum + (target - current_spectrum) / settings.delta_divisor).detach()
        record = {
            "iteration": iteration + 1, "mse_before": error,
            "temporary_target": temporary.tolist(), "accepted": False,
        }
        # A single point has no pair distances or geometry-dependent response.
        if n_points == 1:
            status = "stalled"
            record.update(reason="single_point_has_no_geometry_dependence", mse_after=error)
            history.append(record)
            break
        try:
            candidate, stages, consistency = reconstruct_sweep(
                current, temporary, physical, settings, bound_tensor,
            )
            record.update(stages=stages, consistency=consistency)
        except (ValueError, RuntimeError) as exc:
            status = "numerical_failure"
            record.update(reason=str(exc), mse_after=error)
            history.append(record)
            break
        best_result, best_error, best_fraction = current, error, 0.0
        # These are coordinate interpolations along this reverse sweep, not
        # direct gradients of spectrum error with respect to coordinates.
        trials = []
        for attempt in range(settings.backtracking_steps):
            fraction = 0.5 ** attempt
            trial_positions = current.positions + fraction * (candidate - current.positions)
            try:
                with torch.no_grad():
                    trial = forward_pass(trial_positions, frequencies, **physical)
                trial_error = float(_mse(_spectrum(trial), target))
                if not math.isfinite(trial_error):
                    trials.append({"fraction": fraction, "reason": "nonfinite_spectrum"})
                    continue
                trials.append({"fraction": fraction, "mse": trial_error})
                if trial_error < best_error:
                    best_result, best_error, best_fraction = trial, trial_error, fraction
            except (ValueError, RuntimeError) as exc:
                trials.append({"fraction": fraction, "reason": str(exc)})
        record.update(trials=trials, accepted=best_fraction > 0, fraction=best_fraction, mse_after=best_error)
        history.append(record)
        if best_fraction == 0:
            status = "stalled"
            break
        current, error = best_result, best_error
        if math.sqrt(error) <= settings.spectrum_rmse_tolerance:
            status = "converged"

    return {
        "status": status, "settings": asdict(settings), "physical": physical,
        "n_points": n_points, "n_dimensions": n_dimensions,
        "bounds": None if bound_tensor is None else bound_tensor.tolist(),
        "random_seed": random_seed, "target_spectrum": target.tolist(),
        "initial_positions": initial_positions_saved, "initial_spectrum": initial_spectrum,
        "initial_mse": initial_error, "final_mse": error,
        "initial_rmse": math.sqrt(initial_error), "final_rmse": math.sqrt(error),
        "history": history, **result_to_dict(current),
    }


def run_problem(problem: dict) -> dict:
    """Build a synthetic target or use an explicitly supplied sampled spectrum."""
    frequencies = problem.get("frequencies")
    if frequencies is None:
        frequencies = generate_frequencies(problem["frequency_range"], problem["frequency_resolution"])
    physical = problem["physical"]
    has_spectrum, has_positions = "target_spectrum" in problem, "target_positions" in problem
    if has_spectrum == has_positions:
        raise ValueError("provide exactly one of target_spectrum or target_positions")
    if has_positions:
        with torch.no_grad():
            target_result = forward_pass(problem["target_positions"], frequencies, **physical)
        target = _spectrum(target_result)
    else:
        target = problem["target_spectrum"]
    result = inverse_pass(
        target, frequencies, n_points=problem["n_points"], n_dimensions=problem["n_dimensions"],
        physical=physical, bounds=problem.get("bounds"), random_seed=problem.get("random_seed", 42),
        initial_positions=problem.get("initial_positions"),
        settings=InverseSettings(**problem.get("solver", {})),
    )
    if has_positions:
        result["target_positions"] = problem["target_positions"]
    return result


def solve(problem, *, settings=None, seed=42):
    """Use the shared solver result contract for a continuous PlasmonProblem.

    Reconstructed coordinates are continuous. A lattice problem needs an
    explicitly discrete optimizer, rather than silent rounding of this solver.
    """
    from .base import SolverResult
    from problems.plasmon.problem import PlasmonProblem
    import numpy as np

    if not isinstance(problem, PlasmonProblem):
        raise TypeError("staged_reconstruction requires a PlasmonProblem")
    if problem.grid_spacing is not None:
        raise ValueError("staged_reconstruction supports continuous coordinates, not grid occupancy")
    if problem.target_spectrum is None:
        raise ValueError("set target_spectrum before solving")
    result = inverse_pass(
        problem.target_spectrum, problem.frequencies, n_points=problem.n_points,
        n_dimensions=problem.n_dimensions, physical=problem.physical,
        bounds=problem.bounds, random_seed=seed, settings=settings,
    )
    evaluations = 1 + sum(len(row.get("trials", [])) for row in result["history"])
    history = [result["initial_mse"]] + [row["mse_after"] for row in result["history"]]
    return SolverResult(
        np.asarray(result["positions"]).reshape(-1), result["final_mse"], evaluations, history,
        {"result": result, "accounting": "forward calls only; reverse-stage matrix/gradient work is additional"},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", "-o", type=Path, default=Path("results_inverse.json"))
    args = parser.parse_args(argv)
    problem = json.loads(args.input.read_text(encoding="utf-8"))
    result = run_problem(problem)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['status']}: spectrum RMSE {result['initial_rmse']:.6g} -> {result['final_rmse']:.6g}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
