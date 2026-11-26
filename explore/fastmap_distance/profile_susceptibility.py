"""Repeated shuffled-frequency timing with a fixed Hamiltonian eigensystem."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from problems.plasmon.forward import interaction_matrices, susceptibility_from_eigensystem
from problems.plasmon.problem import PlasmonProblem
from runs import config_path


def benchmark(config, *, n_points=100, seed=42, repeats=10, threads=1,
              log_path="time_analysis.log", output_dir=None):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    problem_config = dict(config["problem"], n_points=n_points)
    problem = PlasmonProblem.from_config(problem_config)
    output = Path(output_dir) if output_dir else Path(__file__).with_name("analysis")
    output.mkdir(parents=True, exist_ok=True)
    omega = np.asarray(problem.frequencies)
    old_threads = torch.get_num_threads()
    timing_ns = np.empty((repeats, len(omega)), dtype=np.int64)
    batch_seconds, orders = [], []
    parameters = {key: problem.physical[key] for key in (
        "gamma", "fermi_level", "boltzmann_constant", "temperature",
    )}
    with Path(log_path).open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 88 + "\n")
        log.write(f"SUSCEPTIBILITY FREQUENCY COMPARISON — {datetime.now(timezone.utc).isoformat()}\n")
        log.write("Fixed geometry/Hamiltonian/eigensystem; CPU float64/complex128; no cProfile.\n")
        log.write("Times include the existing susceptibility helper (including its repeated Fermi/response setup).\n")
        log.write("Exclude geometry sampling, H/eigensystem, dielectric matrices, EELS, and log/CSV/plot I/O.\n")
        log.write("All-frequency sweep retains every output matrix until the sweep ends.\n")
        log.write("Single-frequency statistics are measured calls within shuffled sweeps, not separate process launches.\n")
        log.write(json.dumps({
            "problem": problem.to_config(), "sampling_seed": seed, "repeats": repeats,
            "torch_threads": threads, "numpy": np.__version__, "torch": torch.__version__,
            "shuffle_seed": seed + 1,
        }, indent=2) + "\n")
        log.flush()
        torch.set_num_threads(threads)
        try:
            with torch.no_grad():
                setup_start = time.perf_counter()
                positions = problem.coordinates(problem.sample(seed))
                distances = torch.linalg.vector_norm(positions.T[:, None] - positions.T[None, :], dim=-1)
                _, h = interaction_matrices(distances, **{key: problem.physical[key] for key in (
                    "q", "electron_charge", "epsilon_b", "u0",
                )})
                energies, vectors = torch.linalg.eigh(h)
                order = torch.argsort(energies.abs(), descending=True)
                energies, vectors = energies[order], vectors[:, order]
                setup_seconds = time.perf_counter() - setup_start
                # Warm each part of the frequency range twice, outside measured sweeps.
                warm_indices = sorted({0, len(omega) // 2, len(omega) - 1})
                warm_start = time.perf_counter()
                for _ in range(2):
                    for index in warm_indices:
                        susceptibility_from_eigensystem(energies, vectors, float(omega[index]), **parameters)
                warmup_seconds = time.perf_counter() - warm_start
                log.write(f"geometry_sha256={hashlib.sha256(positions.numpy().tobytes()).hexdigest()}\n")
                log.write(f"shared_setup_seconds={setup_seconds:.9f}\n")
                log.write(f"warmup_calls={2 * len(warm_indices)} warmup_seconds={warmup_seconds:.9f}\n")
                log.flush()
                rng = np.random.default_rng(seed + 1)
                for repeat in range(repeats):
                    frequency_order = rng.permutation(len(omega))
                    orders.append(frequency_order.tolist())
                    matrices = [None] * len(omega)
                    sweep_start = time.perf_counter_ns()
                    for index in frequency_order:
                        frequency = float(omega[index])
                        call_start = time.perf_counter_ns()
                        chi = susceptibility_from_eigensystem(energies, vectors, frequency, **parameters)
                        elapsed = time.perf_counter_ns() - call_start
                        timing_ns[repeat, index] = elapsed
                        matrices[index] = chi
                    elapsed_sweep = (time.perf_counter_ns() - sweep_start) * 1e-9
                    batch_seconds.append(elapsed_sweep)
                    # Validation and deallocation are outside the measured sweep.
                    if not all(bool(torch.isfinite(matrix).all()) for matrix in matrices):
                        raise RuntimeError("nonfinite susceptibility")
                    del matrices, chi
                    message = f"Susceptibility sweep {repeat + 1}/{repeats}: {elapsed_sweep:.6f} s for {len(omega)} frequencies"
                    log.write(message + "\n")
                    log.flush()
                    print(message, flush=True)
            milliseconds = timing_ns * 1e-6
            medians = np.median(milliseconds, axis=0)
            means = milliseconds.mean(axis=0)
            p10, p90 = np.percentile(milliseconds, [10, 90], axis=0)
            summary = {
                "n_points": n_points, "n_frequencies": len(omega), "repeats": repeats,
                "single_call_median_ms": float(np.median(milliseconds)),
                "single_call_mean_ms": float(milliseconds.mean()),
                "all_frequencies_median_s": float(np.median(batch_seconds)),
                "all_frequencies_mean_s": float(np.mean(batch_seconds)),
                "all_frequencies_range_s": [float(min(batch_seconds)), float(max(batch_seconds))],
                "per_frequency_median_range_ms": [float(medians.min()), float(medians.max())],
                "fastest_median_frequency": float(omega[medians.argmin()]),
                "slowest_median_frequency": float(omega[medians.argmax()]),
                "frequency_median_time_pearson_descriptive": float(np.corrcoef(omega, medians)[0, 1]),
            }
            log.write("\nSUSCEPTIBILITY SUMMARY\n" + json.dumps(summary, indent=2) + "\n")
            log.write("\nfrequency_index omega median_ms mean_ms p10_ms p90_ms min_ms max_ms\n")
            for index, frequency in enumerate(omega):
                log.write(f"{index:03d} {frequency:.9f} {medians[index]:.6f} {means[index]:.6f} "
                          f"{p10[index]:.6f} {p90[index]:.6f} {milliseconds[:, index].min():.6f} "
                          f"{milliseconds[:, index].max():.6f}\n")
            with (output / "susceptibility_timing_by_frequency.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["frequency_index", "omega", "median_ms", "mean_ms", "p10_ms", "p90_ms"])
                writer.writerows(zip(range(len(omega)), omega, medians, means, p10, p90))
            with (output / "susceptibility_timing_samples.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["repeat", "order_position", "frequency_index", "omega", "susceptibility_ms"])
                for repeat, frequency_order in enumerate(orders):
                    for position, index in enumerate(frequency_order):
                        writer.writerow([repeat, position, index, omega[index], milliseconds[repeat, index]])
            (output / "susceptibility_timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            log.write(f"Raw samples and frequency summary: {output.resolve()}\n")
            log.write("Interpretation: one geometry and CPU setting; observed variation is not necessarily a frequency effect.\n")
            log.write("STATUS: COMPLETE\n")
        except BaseException as exc:
            log.write(f"STATUS: FAILED — {type(exc).__name__}: {exc}\n")
            raise
        finally:
            torch.set_num_threads(old_threads)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].scatter(np.tile(omega, repeats), milliseconds.reshape(-1), s=6, alpha=0.12, color="gray", label="Individual calls")
    axes[0].fill_between(omega, p10, p90, alpha=0.25, label="10th–90th percentile")
    axes[0].plot(omega, medians, linewidth=1.5, label="Median")
    axes[0].set(xlabel="Frequency", ylabel="Susceptibility time (ms)", title=f"{n_points} electrons; {repeats} shuffled sweeps; {threads} CPU thread(s)")
    axes[0].legend()
    axes[1].plot(range(1, repeats + 1), batch_seconds, "o-")
    axes[1].set(xlabel="Measured sweep", ylabel="All-frequency susceptibility time (s)", title=f"All {len(omega)} frequencies, retaining outputs")
    for axis in axes:
        axis.grid(alpha=0.25)
    plot_path = output / "susceptibility_timing.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f"Plot: {plot_path}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=config_path("distance_dataset.json"))
    parser.add_argument("--n-points", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log", type=Path, default=Path("time_analysis.log"))
    args = parser.parse_args(argv)
    benchmark(json.loads(args.config.read_text()), n_points=args.n_points, seed=args.seed,
              repeats=args.repeats, threads=args.threads, log_path=args.log)


if __name__ == "__main__":
    main()
