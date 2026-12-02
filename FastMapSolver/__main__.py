"""Run the grid FastMap solver against a supplied or synthetic full spectrum."""

from copy import deepcopy
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from problems.plasmon.problem import PlasmonProblem
from .optimizer import solve


def run_experiment(config, *, fastmap_source=None, evaluation_callback=None):
    unknown = set(config) - {"torch_threads", "problem", "target_positions", "target_spectrum", "target_seed", "solver"}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    if sum(key in config for key in ("target_positions", "target_spectrum", "target_seed")) != 1:
        raise ValueError("supply exactly one of target_positions, target_spectrum, or target_seed")
    threads = config.get("torch_threads", 1)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("torch_threads must be a positive integer")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        problem_config = deepcopy(config["problem"])
        if "target_spectrum" in problem_config:
            raise ValueError("put target_spectrum at the experiment top level")
        problem = PlasmonProblem.from_config(problem_config)
        started = time.perf_counter()
        synthetic = "target_spectrum" not in config
        target_positions = None
        if "target_positions" in config:
            target_positions = problem.coordinates(config["target_positions"])
        elif "target_seed" in config:
            target_positions = problem.coordinates(problem.sample(config["target_seed"]))
        target = problem.spectrum(target_positions) if synthetic else config["target_spectrum"]
        target_seconds = time.perf_counter() - started
        problem_config["target_spectrum"] = list(target)
        problem = PlasmonProblem.from_config(problem_config)
        settings = deepcopy(config.get("solver", {}))
        if fastmap_source is not None:
            settings["fastmap_source"] = fastmap_source
        started = time.perf_counter()
        result = solve(problem, **settings, evaluation_callback=evaluation_callback)
        search_seconds = time.perf_counter() - started
        started = time.perf_counter()
        best_spectrum = problem.spectrum(result.best_candidate)
        verification_seconds = time.perf_counter() - started
        verified_metrics = problem.score_spectrum(best_spectrum)
        verified_loss = verified_metrics["objective"]
        if not math.isclose(verified_loss, result.best_objective, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError("final forward verification disagrees with reported objective")
        return {
            "solver": "fastmap_grid", "stop_reason": result.diagnostics["stop_reason"],
            "problem": problem.to_config(), "settings": config.get("solver", {}),
            "torch_threads": threads,
            "best_positions": result.best_candidate.reshape(problem.n_dimensions, problem.n_points).tolist(),
            "best_spectrum": best_spectrum.tolist(), "target_spectrum": list(target),
            "target_positions": target_positions.tolist() if synthetic else None,
            "objective": problem.objective_settings(), "objective_metrics": verified_metrics,
            "best_objective": verified_loss, "spectrum_mse": verified_metrics["spectrum_mse"],
            "spectrum_rmse": verified_metrics["spectrum_rmse"],
            "best_objective_history": result.best_objective_history,
            "objective_loss_history": result.diagnostics["objective_loss_history"],
            "objective_evaluations": result.evaluations,
            "target_generation_forward_calls": int(synthetic), "final_verification_forward_calls": 1,
            "timing_seconds": {"target_generation": target_seconds, "search_including_signatures": search_seconds,
                               "final_verification": verification_seconds},
            "diagnostics": result.diagnostics,
            "effective_settings": result.diagnostics["effective_settings"],
        }
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    from runs import config_path
    from .run_io import execute_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=config_path("fastmap_grid.json"))
    parser.add_argument("--output-dir", "--output", "-o", dest="output_dir", type=Path,
                        help="new run directory; default is a unique directory under outputs/")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--name", help="run-name label; default is the config filename stem")
    parser.add_argument("--fastmap-source", type=Path)
    parser.add_argument("--no-plot", action="store_true", help="defer plotting to the notebook")
    args = parser.parse_args(argv)
    if args.output_dir is not None and args.output_dir.suffix.lower() in (".json", ".png"):
        parser.error("--output-dir takes a directory, e.g. outputs/run_experiment_a")
    directory = execute_run(
        args.config, output_dir=args.output_dir, outputs_root=args.outputs_root, name=args.name,
        fastmap_source=args.fastmap_source, make_plot=not args.no_plot,
    )
    print(f"Output directory: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
