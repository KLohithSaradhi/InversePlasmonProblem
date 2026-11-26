"""Profile exactly one forward run, including per-frequency wall-clock timings."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import cProfile
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import pstats
import time
from unittest.mock import patch

import numpy as np
import torch

from problems.plasmon import forward as forward_module
from problems.plasmon.problem import PlasmonProblem
from runs import config_path


def profile_once(config, *, n_points=100, seed=42, threads=1, log_path="time_analysis.log"):
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    problem_config = dict(config["problem"])
    problem_config["n_points"] = n_points
    problem = PlasmonProblem.from_config(problem_config)
    output = Path(log_path)
    original_threads = torch.get_num_threads()
    calls, frequencies = defaultdict(list), []
    profiler = cProfile.Profile()
    active = None

    def timed(name, function):
        def wrapped(*args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                calls[name].append(elapsed)
                if active is not None and name in ("dielectric_eigensystem", "eels"):
                    active[name] = elapsed
        return wrapped

    original_chi = forward_module.susceptibility_from_eigensystem
    original_eels = forward_module.eels

    def susceptibility(*args, **kwargs):
        nonlocal active
        active = {"index": len(frequencies), "omega": float(args[2]), "started": time.perf_counter()}
        started = time.perf_counter()
        result = original_chi(*args, **kwargs)
        active["susceptibility"] = time.perf_counter() - started
        calls["susceptibility"].append(active["susceptibility"])
        return result

    def eels(*args, **kwargs):
        started = time.perf_counter()
        result = original_eels(*args, **kwargs)
        elapsed = time.perf_counter() - started
        active["eels"] = elapsed
        calls["eels"].append(elapsed)
        # Ends before FirstEELS max reduction, FrequencyResult packaging, and logging.
        active["frequency_span"] = time.perf_counter() - active.pop("started")
        active["remaining"] = active["frequency_span"] - sum(
            active[key] for key in ("susceptibility", "dielectric_eigensystem", "eels")
        )
        frequencies.append(dict(active))
        if len(frequencies) % 10 == 0:
            message = f"Completed {len(frequencies)}/{len(problem.frequencies)} frequencies"
            log.write(message + "\n")
            log.flush()
            print(message, flush=True)
        return result

    with output.open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 88 + "\n")
        log.write(f"ONE FORWARD RUN — {datetime.now(timezone.utc).isoformat()}\n")
        log.write("Clock: time.perf_counter; CPU operations are synchronous.\n")
        log.write("Exactly one measured forward call; no warm-up/repeats, gradients, or solver loop.\n")
        log.write("Imports, interpreter startup, thread setup, and bulk result serialization are excluded.\n")
        log.write("cProfile, timing wrappers, and periodic progress logging add overhead.\n")
        log.write("No claim of representative average throughput can be made from this single run.\n")
        log.write(json.dumps({
            "problem": problem.to_config(), "sampling_seed": seed,
            "grid_sites": problem.n_grid_sites if problem.grid_spacing is not None else None,
            "device": "cpu", "dtype": "float64 / complex128",
            "torch_threads": threads, "previous_torch_threads": original_threads,
            "torch_interop_threads": torch.get_num_interop_threads(),
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
        }, indent=2) + "\n")
        log.flush()
        torch.set_num_threads(threads)
        try:
            sample_started = time.perf_counter()
            positions = problem.sample(seed)
            sampling_seconds = time.perf_counter() - sample_started
            with ExitStack() as stack:
                stack.enter_context(patch.object(
                    forward_module, "interaction_matrices",
                    timed("interaction_matrices_V_H", forward_module.interaction_matrices),
                ))
                stack.enter_context(patch.object(forward_module, "susceptibility_from_eigensystem", susceptibility))
                stack.enter_context(patch.object(forward_module, "eels", eels))
                stack.enter_context(patch.object(torch.linalg, "eigh", timed("hamiltonian_eigh", torch.linalg.eigh)))
                stack.enter_context(patch.object(torch.linalg, "eig", timed("dielectric_eigensystem", torch.linalg.eig)))
                with torch.no_grad():
                    forward_started = time.perf_counter()
                    result = profiler.runcall(problem.forward, positions)
                    forward_seconds = time.perf_counter() - forward_started
            if len(frequencies) != len(problem.frequencies):
                raise RuntimeError("profile did not record all requested frequencies")
            spectrum = np.array([item.first_eels for item in result.frequency_results])
            if not np.isfinite(spectrum).all():
                raise RuntimeError("forward result contains a nonfinite spectrum")
            log.write("\nWALL-CLOCK SUMMARY (seconds)\n")
            log.write(f"sampling={sampling_seconds:.9f}\n")
            log.write(f"forward_including_input_validation={forward_seconds:.9f}\n")
            log.write(f"sampling_plus_forward={sampling_seconds + forward_seconds:.9f}\n")
            measured_stages = sum(sum(values) for values in calls.values())
            log.write(f"other_forward_work_and_instrumentation={forward_seconds - measured_stages:.9f}\n")
            log.write("\nSTAGE SUMMARY (nonoverlapping timed calls; inclusive within each stage)\n")
            log.write("stage calls total_s mean_s min_s max_s percent_of_forward\n")
            stage_totals = {}
            for name, values in calls.items():
                total = sum(values)
                stage_totals[name] = total
                log.write(f"{name} {len(values)} {total:.9f} {np.mean(values):.9f} "
                          f"{min(values):.9f} {max(values):.9f} {100 * total / forward_seconds:.3f}\n")
            log.write("\nPER-FREQUENCY TIMES (seconds; zero-based frequency index)\n")
            log.write("index omega susceptibility_s dielectric_eig_s eels_s remaining_s frequency_span_s\n")
            log.write("remaining includes dielectric matrix construction, eigenpair ordering, and Python overhead.\n")
            log.write("frequency_span excludes final max reduction and result packaging; it is not a complete iteration.\n")
            for row in frequencies:
                log.write(f"{row['index']:03d} {row['omega']:.9f} {row['susceptibility']:.9f} "
                          f"{row['dielectric_eigensystem']:.9f} {row['eels']:.9f} "
                          f"{row['remaining']:.9f} {row['frequency_span']:.9f}\n")
            stream = io.StringIO()
            stats = pstats.Stats(profiler, stream=stream)
            stats.sort_stats("cumulative").print_stats(50)
            log.write("\nFUNCTION PROFILE — top 50 by cumulative time (nested; do not sum)\n")
            log.write(stream.getvalue())
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(30)
            log.write("\nFUNCTION PROFILE — top 30 by self time\n" + stream.getvalue())
            log.write(f"\nSpectrum finite: True; min={spectrum.min():.12g}; max={spectrum.max():.12g}\n")
            log.write("STATUS: COMPLETE\n")
        except BaseException as exc:
            log.write(f"\nSTATUS: FAILED — {type(exc).__name__}: {exc}\n")
            log.flush()
            raise
        finally:
            torch.set_num_threads(original_threads)
    return {"log": str(output.resolve()), "sampling_seconds": sampling_seconds,
            "forward_seconds": forward_seconds, "stage_seconds": stage_totals}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=config_path("distance_dataset.json"))
    parser.add_argument("--n-points", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log", type=Path, default=Path("time_analysis.log"))
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = profile_once(config, n_points=args.n_points, seed=args.seed, threads=args.threads, log_path=args.log)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
