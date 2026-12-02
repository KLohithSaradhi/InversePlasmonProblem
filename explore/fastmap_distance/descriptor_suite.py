"""Run the bounded descriptor study, checkpointed trials, and a saved report.

python -m explore.fastmap_distance.descriptor_suite runs/descriptor_suite.json
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

from FastMapSolver.run_io import _provenance, _write_json, LOCAL_ZONE
from .descriptor_study import METHODS, run_offline, write_csv, top_peaks, peak_scores


def now():
    return datetime.now(timezone.utc).isoformat()


def trial(config_path, output, event_path, recover_from=None):
    from FastMapSolver.checkpoint import ForwardCheckpoint, checkpoint_forward_calls, recovery_fingerprint
    from FastMapSolver.instrumentation import timing_events
    from FastMapSolver.run_io import execute_run
    config = json.loads(config_path.read_text())
    cache = ForwardCheckpoint(output / "checkpoint.sqlite3", recovery_fingerprint(config),
                              Path(recover_from) / "checkpoint.sqlite3" if recover_from else None)
    try:
        with timing_events(event_path), checkpoint_forward_calls(cache):
            execute_run(config_path, output_dir=output)
    finally:
        if output.exists():
            _write_json(output / "checkpoint_stats.json", cache.stats)


def fine_finalist(root, run_dir, count):
    import torch
    from problems.plasmon.problem import PlasmonProblem
    torch.set_num_threads(1)
    result = json.loads((run_dir / "results.json").read_text())
    config = result["problem"]
    config.pop("target_spectrum", None)
    frequencies = np.linspace(0.1, 30.0, count)
    config["frequencies"] = frequencies.tolist()
    problem = PlasmonProblem.from_config(config)
    clock = time.perf_counter()
    target = problem.spectrum(result["target_positions"])
    target_seconds = time.perf_counter() - clock
    clock = time.perf_counter()
    best = problem.spectrum(result["best_positions"])
    best_seconds = time.perf_counter() - clock
    config["target_spectrum"] = target.tolist()
    score_problem = PlasmonProblem.from_config(config)
    fine_metrics = score_problem.score_spectrum(best)
    target_peaks, best_peaks = top_peaks(frequencies, target), top_peaks(frequencies, best)
    np.savez_compressed(root / f"fine_{run_dir.name}.npz", frequencies=frequencies, target=target, best=best)
    _write_json(root / f"fine_{run_dir.name}.json", {
        "run": run_dir.name, "frequency_count": count, "frequency_range": [0.1, 30.0],
        "fine_rmse": float(np.sqrt(np.mean((target-best)**2))), "objective_grid_rmse": result["spectrum_rmse"],
        "target_seconds": target_seconds, "best_seconds": best_seconds,
        "objective": result.get("objective", {"type": "mse"}),
        "fine_objective": fine_metrics["objective"], "objective_grid_loss": result["best_objective"],
        "fine_objective_metrics": fine_metrics,
        "target_peak_frequencies": target_peaks.tolist(), "best_peak_frequencies": best_peaks.tolist(),
        **peak_scores(target_peaks, best_peaks, [0.1, 30.0]),
    })


def child_phase(root, state, label, arguments, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        state["phases"].append({"name": label, "status": "not_started_runtime_cap"})
        _write_json(root / "suite.json", state)
        return False
    entry = {"name": label, "status": "running", "started_utc": now(), "command": arguments}
    state["phases"].append(entry)
    _write_json(root / "suite.json", state)
    clock = time.monotonic()
    print(f"{now()} START {label} (remaining budget {remaining:.1f}s)", flush=True)
    env = {**os.environ, "MPLCONFIGDIR": "/tmp/eels-matplotlib", "MPLBACKEND": "Agg",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with (root / "logs" / f"{label}.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(arguments, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        entry["pid"] = process.pid
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    entry["status"] = "runtime_cap"
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    break
                _write_json(root / "heartbeat.json", {"utc": now(), "phase": label, "child_pid": process.pid,
                                                       "phase_seconds": time.monotonic()-clock,
                                                       "remaining_seconds": remaining})
                try:
                    code = process.wait(timeout=min(10, remaining))
                    entry["status"] = "complete" if code == 0 else "failed"
                    break
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            entry["status"] = "interrupted"
            raise
        finally:
            entry.update(finished_utc=now(), seconds=time.monotonic()-clock, returncode=process.returncode)
            _write_json(root / "suite.json", state)
    print(f"{now()} {entry['status'].upper()} {label} ({entry['seconds']:.2f}s)", flush=True)
    return entry["status"] == "complete"


def source_snapshot(root):
    repo = Path(__file__).resolve().parents[2]
    sources = {}
    for directory in ("FastMapSolver", "problems", "solvers", "explore/fastmap_distance"):
        for path in sorted((repo / directory).rglob("*.py")):
            relative = path.relative_to(repo)
            target = root / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    from FastMapSolver.optimizer import _load_fastmap
    external = Path(_load_fastmap().__file__).parent
    for path in ([external / "fastmap.py"] if (external / "fastmap.py").exists() else sorted(external.rglob("*.py"))):
        relative = Path("external_fastmap_bbo") / path.relative_to(external)
        target = root / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_json(root / "source_hashes.json", sources)


def build_schedule(config, root):
    base = json.loads(Path(config["optimization"]["base_config"]).read_text())
    settings = config["optimization"]
    schedule = []
    rng = np.random.default_rng(config["seed"])
    targets = settings.get("target_seeds", [None])
    for target_index, target_seed in enumerate(targets):
        for seed in settings["seeds"]:
            names = list(settings.get("methods", METHODS))
            rng.shuffle(names)
            for name in names:
                trial_config = deepcopy(base)
                if "objective" in config:
                    trial_config["problem"]["objective"] = deepcopy(config["objective"])
                if target_seed is not None:
                    for key in ("target_positions", "target_spectrum", "target_seed"):
                        trial_config.pop(key, None)
                    trial_config["target_seed"] = target_seed
                trial_config["torch_threads"] = 1
                solver = trial_config["solver"]
                solver["distance"] = METHODS[name]
                solver["pool_size"] = settings["pool_size"]
                solver["run"].update(seed=seed, evaluation_budget=settings["evaluation_budget"])
                solver["search"].update(num_starts=settings["num_starts"], k=settings["k"],
                                         round_evaluation_budget=settings["round_evaluation_budget"])
                label = f"{name}_target{target_index}_seed{seed}"
                path = root / "configs" / f"{label}.json"
                _write_json(path, trial_config)
                schedule.append({"name": label, "method": name, "seed": seed, "target_index": target_index,
                                 "config": str(path), "output": str(root / "trials" / label)})
    _write_json(root / "schedule.json", schedule)
    return schedule


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    root = Path(root)
    state = json.loads((root / "suite.json").read_text())
    peak_objective = json.loads((root / "config.json").read_text()).get("objective", {}).get("type") == "peaks"
    schedule = json.loads((root / "schedule.json").read_text())
    rows = []
    for entry in schedule:
        path = Path(entry["output"])
        metadata = json.loads((path / "metadata.json").read_text()) if (path / "metadata.json").exists() else {}
        row = {"method": entry["method"], "seed": entry["seed"], "target_index": entry["target_index"],
               "run": entry["name"], "status": metadata.get("status", "not_started"),
               "wall_seconds": metadata.get("elapsed_seconds"), "error": metadata.get("error")}
        if (path / "results.json").exists():
            result = json.loads((path / "results.json").read_text())
            distance = result["diagnostics"]["distance"]
            row.update(rmse=result["spectrum_rmse"], mse=result.get("spectrum_mse", result["spectrum_rmse"]**2),
                       spectrum_mse=result.get("spectrum_mse", result["spectrum_rmse"]**2),
                       objective_loss=result["best_objective"],
                       peak_recall=result.get("objective_metrics", {}).get("peak_recall"),
                       peak_precision=result.get("objective_metrics", {}).get("peak_precision"),
                       objective_evaluations=result["objective_evaluations"],
                       objective_seconds=result["diagnostics"].get("objective_total_seconds"),
                       signature_seconds=distance["signature_seconds"], signature_evaluations=distance["signature_evaluations"],
                       distance_seconds=distance["distance_seconds"], distance_calls=distance["distance_calls"],
                       search_seconds=result["timing_seconds"]["search_including_signatures"],
                       target_generation_seconds=result["timing_seconds"]["target_generation"],
                       final_verification_seconds=result["timing_seconds"]["final_verification"])
        rows.append(row)
    write_csv(root / "optimization_summary.csv", rows)
    frame = pd.DataFrame(rows)
    complete = frame[frame["status"] == "complete"]
    group = None
    if len(complete):
        group = complete.groupby("method").agg(completed=("rmse", "size"), median_rmse=("rmse", "median"),
                                              median_objective=("objective_loss", "median"),
                                              mean_objective=("objective_loss", "mean"),
                                              median_analysis_mse=("spectrum_mse", "median"),
                                              min_rmse=("rmse", "min"), max_rmse=("rmse", "max"),
                                              median_wall_seconds=("wall_seconds", "median"),
                                              median_signature_seconds=("signature_seconds", "median"),
                                              median_objective_seconds=("objective_seconds", "median")).reset_index()
        group.to_csv(root / "optimization_aggregate.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        colors = dict(zip(METHODS, plt.cm.tab10.colors))
        for entry in schedule:
            path = Path(entry["output"]) / "evaluations.jsonl"
            if not path.exists():
                continue
            events = [json.loads(line) for line in path.read_text().splitlines()]
            if not events:
                continue
            color = colors[entry["method"]]
            y = np.asarray([e["best_objective"] for e in events])
            if not peak_objective:
                y = np.sqrt(y)
            axes[0].plot([e["evaluation"] for e in events], y, color=color, alpha=.65)
            axes[1].plot([e["elapsed_seconds"] for e in events], y, color=color, alpha=.65,
                         label=entry["method"] if entry["seed"] == schedule[0]["seed"] else None)
        for ax in axes:
            ax.set_yscale("log")
            ax.set_ylabel("Best peak assignment loss" if peak_objective else "Best full-spectrum RMSE")
            ax.grid(alpha=.2)
        axes[0].set_xlabel("Fresh objective evaluations")
        axes[1].set_xlabel("Elapsed wall time (seconds, including signatures)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root / "optimization_comparison.png", dpi=160)
        plt.close(fig)
    text = ["# Descriptor experiment results", "", f"Suite status: **{state['status']}**. Started {state['started_utc']}.",
            f"Experiment wall time: {state.get('elapsed_seconds', 0):.2f} seconds; cap {state['runtime_cap_seconds']} seconds.", "",
            ("Peak assignment alone drove optimization; full-spectrum MSE/RMSE are analysis-only diagnostics (weight zero). "
             if peak_objective else "The existing finite-temperature forward model and full-spectrum objective were retained. ") +
            "Descriptor distributions use normalized W1; they encode frequencies and do not reproduce EELS amplitudes. "
            "The PDF's off-diagonal f-sum sign was corrected to H_ab rho_ab and checked independently.", ""]
    offline = root / "offline"
    if (offline / "correlations.csv").exists():
        corr = pd.read_csv(offline / "correlations.csv")
        held = corr[corr["split"] == "heldout"]
        text += ["## Held-out descriptor quality", "", "Reference: the archived 100-frequency spectrum over 0.1–5.0. "
                 "Development and held-out configurations are disjoint. Pair coverage and numerical failures are reported; "
                 "common-valid and Coulomb-definiteness comparisons are in conditional_correlations.csv.", "",
                 "| Method | Valid pairs | Spearman | Pearson |", "|---|---:|---:|---:|"]
        for _, row in held.iterrows():
            text.append(f"| {row['method']} | {row['pairs']} | {row['spearman']:.4f} | {row['pearson']:.4f} |")
        text += ["", "[Configuration-bootstrap intervals](offline/bootstrap_intervals.csv); "
                 "[neighbor quality](offline/neighbors.csv); [fine-band correlations](offline/fine_band_correlations.csv).", ""]
        times = pd.read_csv(offline / "signature_timings.csv")
        timing = times[times["status"] == "complete"].groupby("method")["seconds"].agg(["count", "median", "mean", "min", "max"])
        timing.to_csv(root / "descriptor_timing_summary.csv")
        text += ["## Descriptor construction timing", "", "Cold signature calls include geometry/matrix construction and eigensystems; "
                 "CSV read and cache hits are excluded. Repeated measurements are saved separately. "
                 "Distance-call samples include callback validation and instrumentation; monotonic wall time is used throughout.", "",
                 "| Method | Successful signatures | Median milliseconds |", "|---|---:|---:|"]
        for name, row in timing.iterrows():
            text.append(f"| {name} | {int(row['count'])} | {1000*row['median']:.4f} |")
        failures = json.loads((offline / "descriptor_failures.json").read_text())
        text += ["", f"Failed descriptor constructions: **{len(failures)}**; every failure is retained in descriptor_failures.json.", ""]
        if (offline / "physics_checks.csv").exists():
            checks = pd.read_csv(offline / "physics_checks.csv")
            text += [f"Fine-grid physics checks: {len(checks)} configurations. Maximum relative f-sum error "
                     f"{checks.fsum_relative_error.max():.3g}; response identity error {checks.response_relative_error.max():.3g}.", ""]
        if (offline / "peak_scores.csv").exists():
            peaks = pd.read_csv(offline / "peak_scores.csv")
            peaks.groupby("method")[["directed_top4_error", "symmetric_assignment_error"]].mean().to_csv(root / "peak_score_summary.csv")
        fig, ax = plt.subplots(figsize=(9, 5))
        ordered = held.sort_values("spearman")
        ax.barh(ordered.method, ordered.spearman)
        ax.set_xlabel("Held-out Spearman correlation with stored-spectrum RMSE")
        fig.tight_layout()
        fig.savefig(root / "descriptor_quality.png", dpi=160)
        plt.close(fig)
    text += ["## Optimization pilot", "", f"Completed {len(complete)} of {len(schedule)} scheduled trials. "
             "Each trial uses paired search seeds, the same target and initial sampling policy, "
             "and a fixed full-spectrum objective. Search trajectories diverge after distance-guided choices.", ""]
    if group is not None:
        if peak_objective:
            text += ["| Method | Complete | Median peak loss | Median analysis MSE | Median wall seconds |", "|---|---:|---:|---:|---:|"]
            for _, row in group.sort_values("median_objective").iterrows():
                text.append(f"| {row['method']} | {int(row['completed'])} | {row['median_objective']:.6g} | "
                            f"{row['median_analysis_mse']:.6g} | {row['median_wall_seconds']:.2f} |")
        else:
            text += ["| Method | Complete | Median RMSE | Range | Median wall seconds |", "|---|---:|---:|---|---:|"]
            for _, row in group.sort_values("median_rmse").iterrows():
                text.append(f"| {row['method']} | {int(row['completed'])} | {row['median_rmse']:.6g} | "
                            f"{row['min_rmse']:.6g}–{row['max_rmse']:.6g} | {row['median_wall_seconds']:.2f} |")
        leader = group.loc[group.median_objective.idxmin()]
        text += ["", f"Lowest median active-objective loss: **{leader['method']}** "
                 f"({leader['median_objective']:.6g}). Three seeds and one target do not establish general superiority.", ""]
    failed = [row for row in rows if row["status"] != "complete"]
    for row in failed:
        text.append(f"- {row['run']}: {row['status']}; {row.get('error') or 'see suite.json and phase log'}")
    text += ["", "## Interpretation and reproducibility", "",
             "The broad-band validation uses 6,001 frequencies over 0.1–30; stored sampled-spectrum baselines "
             "still use their configured narrow-band samples in the offline analysis. The optimization baselines "
             "use fractions of the actual 6,001-frequency objective grid. Casida modes need not be visible EELS peaks; "
             "charge_norm is only a nonnegative oscillator-strength proxy. Bare transitions can align with peaks "
             "when coupling is weak, so exact response algebra alone does not establish the best search distance.", "",
             "Source snapshots/hashes, exact configs, dataset manifest/checksums, split, raw descriptor arrays, "
             "pair distances, configuration-bootstrap samples, phase logs, objective timings, per-signature timings, "
             "distance-call totals and first 256 raw timing samples per run, checkpoint databases and numerical "
             "failures are archived. Nested phase timings overlap and must not be summed. "
             "Failures are never silently resampled or converted into zero frequencies.", ""]
    (root / "REPORT.md").write_text("\n".join(text), encoding="utf-8")


def run_suite(config_file, output=None):
    config_file = Path(config_file).resolve()
    config = json.loads(config_file.read_text())
    started = time.monotonic()
    cap = config.get("runtime_cap_seconds", 7200)
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not np.isfinite(cap) or cap <= 0:
        raise ValueError("runtime_cap_seconds must be finite and positive")
    if output is None:
        stamp = datetime.now(LOCAL_ZONE).strftime("%Y%m%d_%H%M%S")
        output = Path("outputs") / f"descriptor_suite_{stamp}_{uuid.uuid4().hex[:8]}"
    root = Path(output).resolve()
    root.mkdir(exist_ok=False, parents=True)
    for name in ("configs", "trials", "logs", "timing_events"):
        (root / name).mkdir()
    (root / "config.json").write_bytes(config_file.read_bytes())
    state = {"status": "running", "started_utc": now(), "runtime_cap_seconds": cap,
             "config_source": str(config_file), "output": str(root), "provenance": _provenance(),
             "pid": os.getpid(), "phases": []}
    _write_json(root / "suite.json", state)
    source_snapshot(root)
    schedule = build_schedule(config, root)
    deadline = started + cap
    command = [sys.executable, "-m", "explore.fastmap_distance.descriptor_suite"]
    try:
        if config.get("offline") is not None:
            child_phase(root, state, "offline", [*command, str(root / "config.json"), "--phase", "offline", "--output", str(root / "offline")], deadline)
        for entry in schedule:
            if time.monotonic() >= deadline:
                break
            child_phase(root, state, entry["name"], [*command, entry["config"], "--phase", "trial", "--output", entry["output"],
                                                   "--events", str(root / "timing_events" / f"{entry['name']}.jsonl")], deadline)
        # Independently verify the best trial from each of the two best methods.
        finalists = {}
        for entry in schedule:
            path = Path(entry["output"]) / "results.json"
            if path.exists():
                value = json.loads(path.read_text())["best_objective"]
                if entry["method"] not in finalists or value < finalists[entry["method"]][0]:
                    finalists[entry["method"]] = value, entry
        for _, entry in sorted(finalists.values(), key=lambda pair: pair[0])[:2]:
            if time.monotonic() >= deadline:
                break
            child_phase(root, state, f"fine_{entry['name']}", [*command, str(root / "config.json"), "--phase", "fine", "--output", str(root),
                                                             "--run-dir", entry["output"]], deadline)
        if time.monotonic() >= deadline:
            state["status"] = "runtime_cap"
        elif any(p["status"] != "complete" for p in state["phases"]):
            state["status"] = "complete_with_failures"
        else:
            state["status"] = "complete"
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        traceback.print_exc()
        raise
    finally:
        state.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
        _write_json(root / "suite.json", state)
        try:
            report(root)
        except BaseException:
            (root / "report_error.log").write_text(traceback.format_exc())
            traceback.print_exc()
        _write_json(root / "heartbeat.json", {"utc": now(), "phase": "finished", "status": state["status"]})
        print(f"Suite directory: {root}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("suite", "offline", "trial", "fine", "report"), default="suite")
    parser.add_argument("--events", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--recover-from", type=Path)
    args = parser.parse_args()
    if args.phase == "suite":
        run_suite(args.config, args.output)
    elif args.phase == "offline":
        config = json.loads(args.config.read_text())
        run_offline({"seed": config["seed"], **config["offline"]}, args.output)
    elif args.phase == "trial":
        trial(args.config, args.output, args.events, args.recover_from)
    elif args.phase == "fine":
        config = json.loads(args.config.read_text())
        fine_finalist(args.output, args.run_dir, config.get("final_validation_frequency_count", 48001))
    elif args.phase == "report":
        report(args.output)


if __name__ == "__main__":
    main()
