"""Self-contained run directories with input snapshots, progress, and provenance."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import torch


LOCAL_ZONE = ZoneInfo("America/Los_Angeles")


def _now():
    return datetime.now(timezone.utc)


def _write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class _Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


def _provenance():
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        try:
            process = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
            return process.stdout.strip() if process.returncode == 0 else None
        except OSError:
            return None

    sources = {}
    for directory in (root / "FastMapSolver", root / "problems", root / "solvers"):
        for path in sorted(directory.rglob("*.py")):
            sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        matplotlib_version = importlib.metadata.version("matplotlib")
    except importlib.metadata.PackageNotFoundError:
        matplotlib_version = None
    return {
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
        "matplotlib": matplotlib_version, "platform": platform.platform(),
        "device": "cpu", "precision": "float64/complex128", "repository": str(root),
        "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
        "source_sha256": sources,
        "analysis_versions": {name: importlib.metadata.version(name) for name in ("scipy", "pandas")
                              if importlib.util.find_spec(name) is not None},
    }


def execute_run(config_file, *, output_dir=None, outputs_root="outputs", name=None,
                fastmap_source=None, make_plot=True):
    """Run once in a new directory. Failures retain the config, log, and metadata.

    Directory creation is exclusive: repeating a name never overwrites an old
    run. The original config is copied byte for byte, before parsing/execution.
    """
    from .__main__ import run_experiment

    config_file = Path(config_file).resolve()
    config_bytes = config_file.read_bytes()
    started = _now()
    if output_dir is None:
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", name or config_file.stem).strip("_") or "experiment"
        stamp = started.astimezone(LOCAL_ZONE).strftime("%Y%m%d_%H%M%S")
        output_dir = Path(outputs_root) / f"run_{label}_{stamp}_{uuid.uuid4().hex[:8]}"
    output = Path(output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "config.json").write_bytes(config_bytes)
    metadata = {
        "schema_version": 1, "run_id": output.name, "status": "running",
        "started_utc": started.isoformat(), "started_local": started.astimezone(LOCAL_ZONE).isoformat(),
        "config_source": str(config_file), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "output_directory": str(output), "working_directory": str(Path.cwd()),
        "command": sys.argv, "make_plot": make_plot,
        "overrides": {"fastmap_source": str(Path(fastmap_source).resolve()) if fastmap_source else None},
        "provenance": _provenance(),
    }
    _write_json(output / "metadata.json", metadata)
    clock = time.perf_counter()
    evaluations_written = 0
    with (output / "run.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            def message(text):
                print(f"{_now().astimezone(LOCAL_ZONE).isoformat(timespec='milliseconds')} {text}", flush=True)

            try:
                message(f"START {output.name}; config={config_file}")
                config = json.loads(config_bytes)
                message(f"Requested settings: {json.dumps(config.get('solver', {}), sort_keys=True)}")
                with (output / "evaluations.jsonl").open("x", encoding="utf-8") as events:
                    def on_evaluation(event):
                        nonlocal evaluations_written
                        row = {**event, "elapsed_seconds": time.perf_counter() - clock,
                               "timestamp_utc": _now().isoformat()}
                        events.write(json.dumps(row, allow_nan=False) + "\n")
                        events.flush()
                        evaluations_written += 1
                        message(f"evaluation={row['evaluation']} round={row['round']} "
                                f"loss={row['loss']:.10g} best={row['best_objective']:.10g}" +
                                (f" analysis_MSE={row['spectrum_mse']:.10g}" if "spectrum_mse" in row else ""))

                    result = run_experiment(config, fastmap_source=fastmap_source, evaluation_callback=on_evaluation)
                _write_json(output / "results.json", result)
                resolved = {
                    "problem": result["problem"], "target_positions": result["target_positions"],
                    "solver": result["effective_settings"], "torch_threads": result["torch_threads"],
                }
                _write_json(output / "resolved_config.json", resolved)
                fields = ["evaluation", "candidate_index", "loss", "best_objective", "round", "phase"]
                for row in result["diagnostics"]["evaluation_history"]:
                    fields.extend(key for key, value in row.items() if key not in fields and not isinstance(value, (dict, list)))
                with (output / "loss_history.csv").open("x", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(result["diagnostics"]["evaluation_history"])
                if make_plot:
                    from .plotting import plot_result
                    plot_result(result, output / "summary.png")
                distance_stats = (result["diagnostics"].get("distance") or
                                  result["diagnostics"].get("susceptibility_distance"))
                _write_json(output / "timing_samples.json", {
                    "objective_seconds": result["diagnostics"].get("objective_timing_seconds", []),
                    "signature_samples": distance_stats.get("signature_timing_samples", []),
                    "distance_samples_first_256_seconds": distance_stats.get("distance_timing_samples_first_256_seconds", []),
                    "distance_calls": distance_stats.get("distance_calls", 0),
                    "distance_total_seconds": distance_stats.get("distance_seconds", 0),
                    "phases_seconds": result["timing_seconds"],
                    "note": "Monotonic wall time; phase totals include nested operations and must not be added together.",
                })
                metadata.update(
                    status="complete", stop_reason=result["stop_reason"],
                    objective_evaluations=result["objective_evaluations"],
                    signature_evaluations=distance_stats["signature_evaluations"],
                    distance=distance_stats,
                    best_objective=result["best_objective"], spectrum_rmse=result["spectrum_rmse"],
                    objective=result.get("objective", {"type": "mse"}),
                    spectrum_mse=result.get("spectrum_mse", result["spectrum_rmse"]**2),
                    effective_settings=result["effective_settings"],
                    timing_seconds=result["timing_seconds"],
                    external_fastmap_module=result["diagnostics"]["external_fastmap_module"],
                )
                external = Path(result["diagnostics"]["external_fastmap_module"]).parent
                metadata["external_source_sha256"] = {
                    str(path.relative_to(external)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in ([Path(result["diagnostics"]["external_fastmap_module"])] if Path(result["diagnostics"]["external_fastmap_module"]).name == "fastmap.py" else sorted(external.rglob("*.py")))
                }
                message(f"Distance settings: {json.dumps(result['effective_settings'].get('distance', {}), sort_keys=True)}")
                message(f"Signature work: {json.dumps(distance_stats, sort_keys=True)}")
                message(f"COMPLETE stop_reason={result['stop_reason']} objective={result['best_objective']:.8g} "
                        f"analysis_RMSE={result['spectrum_rmse']:.8g}")
            except BaseException as exc:
                metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                error_type=type(exc).__name__, error=str(exc))
                message(f"{metadata['status'].upper()}: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                raise
            finally:
                finished = _now()
                metadata.update(finished_utc=finished.isoformat(), elapsed_seconds=time.perf_counter() - clock,
                                logged_objective_evaluations=evaluations_written,
                                artifacts=sorted(path.name for path in output.iterdir() if path.is_file()))
                _write_json(output / "metadata.json", metadata)
    return output
