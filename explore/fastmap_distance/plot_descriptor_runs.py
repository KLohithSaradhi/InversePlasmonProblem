"""Plot every scheduled trial using saved results only; never run the model.

python -m explore.fastmap_distance.plot_descriptor_runs outputs/descriptor_suite_...
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np

from FastMapSolver.plotting import _plot_positions
from .descriptor_study import write_csv


LABELS = {
    "casida": "Full Casida",
    "compressed_casida": "Compressed Casida (3 bins)",
    "fsum": "f-sum Laplacian",
    "bare_transitions": "Bare transitions",
    "coulomb_eigenvalues": "Coulomb eigenvalues",
    "susceptibility": "Susceptibility",
    "spectrum10": "10% spectrum",
    "spectrum50": "50% spectrum",
}
COLORS = dict(zip(LABELS, plt.cm.tab10.colors))


def is_peak(run):
    return (run.get("result") or {}).get("objective", {}).get("type") == "peaks"


def primary_history(run):
    values = np.asarray(run["result"]["best_objective_history"])
    return values if is_peak(run) else np.sqrt(values)


def primary_label(runs):
    return "Peak assignment loss" if any(is_peak(r) for r in runs) else "Full-spectrum RMSE"


def load_runs(root):
    """Use local schedule names, allowing the archive to move to a new path."""
    schedule = json.loads((root / "schedule.json").read_text())
    runs = []
    for item in schedule:
        folder = root / "trials" / item["name"]
        metadata = json.loads((folder / "metadata.json").read_text())
        result_path = folder / "results.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        event_path = folder / "evaluations.jsonl"
        events = [json.loads(line) for line in event_path.read_text().splitlines()] if event_path.exists() else []
        if result is not None:
            assert len(result["best_objective_history"]) == result["objective_evaluations"]
            assert len(events) == result["objective_evaluations"]
            assert np.isclose(result["best_objective_history"][-1], result["best_objective"])
        runs.append({**item, "metadata": metadata, "result": result, "events": events,
                     "config": json.loads((folder / "config.json").read_text())})
    return runs


def failure_text(run):
    return f"FAILED\n{run['metadata'].get('error', 'No saved result')}\nNo completed objective evaluations"


def style_axis(ax):
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


def individual_figure(run):
    result, meta = run["result"], run["metadata"]
    fig = plt.figure(figsize=(12, 8.6), layout="constrained")
    title = f"{LABELS.get(run['method'], run['method'])} | seed {run['seed']} | target {run['target_index']}"
    fig.suptitle(title, fontsize=16, fontweight="bold")
    if result is None:
        ax = fig.add_subplot(211)
        ax.set_axis_off()
        ax.text(.5, .62, failure_text(run), ha="center", va="center", fontsize=15, color="#a52828", linespacing=1.8)
        ax.text(.5, .18, f"Recorded wall time: {meta.get('elapsed_seconds', 0):.3f} seconds\n"
                "No loss curve or final spectrum is available.", ha="center", va="center", fontsize=11)
        problem = run["config"]["problem"]
        _plot_positions(fig, 212, run["config"].get("target_positions"), problem,
                        title="Configured target geometry", color="tab:orange")
        return fig
    color = COLORS[run["method"]]
    best = primary_history(run)
    raw = np.asarray(result["objective_loss_history"])
    if not is_peak(run):
        raw = np.sqrt(raw)
    x = np.arange(1, len(best) + 1)
    ax = fig.add_subplot(221)
    ax.scatter(x, raw, s=9, alpha=.3, color=color, label="Evaluated candidate")
    ax.step(x, best, where="post", color=color, lw=2, label="Best so far")
    ax.set(xlabel="Objective evaluations", ylabel=primary_label([run]), yscale="log",
           title=f"Active loss {best[-1]:.6f} | {len(x)} evaluations")
    ax.legend(fontsize=9)
    style_axis(ax)
    ax = fig.add_subplot(222)
    frequencies = np.asarray(result["problem"]["frequencies"])
    ax.plot(frequencies, result["target_spectrum"], color="black", lw=1.2, label="Target")
    ax.plot(frequencies, result["best_spectrum"], color=color, lw=1, alpha=.85, label="Best found")
    ax.set(xlabel="Frequency", ylabel="FirstEELS",
           title=f"Analysis RMSE {result['spectrum_rmse']:.4f} | wall {meta['elapsed_seconds']:.1f} s")
    ax.legend(fontsize=9)
    style_axis(ax)
    _plot_positions(fig, 223, result.get("target_positions"), result["problem"],
                    title="Target geometry", color="tab:orange")
    _plot_positions(fig, 224, result["best_positions"], result["problem"],
                    title="Best found geometry", color=color)
    return fig


def small_multiples(runs, methods, seeds, kind, output):
    fig, axes = plt.subplots(len(methods), len(seeds), figsize=(15, 2.7 * len(methods)),
                             sharex=True, sharey=kind != "spectra", squeeze=False, layout="constrained")
    lookup = {(r["method"], r["seed"]): r for r in runs}
    all_best = [primary_history(r) for r in runs if r["result"] is not None]
    if kind not in ("spectra", "mse"):
        lo, hi = min(v.min() for v in all_best), max(v.max() for v in all_best)
        padding = (hi-lo) * .06
    for i, method in enumerate(methods):
        for j, seed in enumerate(seeds):
            ax = axes[i, j]
            run = lookup[(method, seed)]
            result = run["result"]
            if i == 0:
                ax.set_title(f"Seed {seed}", fontsize=13, fontweight="bold")
            if j == 0:
                ax.set_ylabel(LABELS[method], fontsize=10, labelpad=14)
            if result is None:
                ax.set_facecolor("#fff0f0")
                ax.text(.5, .5, failure_text(run), transform=ax.transAxes, ha="center", va="center",
                        fontsize=9, color="#a52828", wrap=True)
            elif kind == "mse":
                events = run["events"]
                ax.plot([e["evaluation"] for e in events], [e["incumbent_spectrum_mse"] for e in events],
                        color=COLORS[method], lw=1.4)
                ax.scatter([e["evaluation"] for e in events], [e["spectrum_mse"] for e in events],
                           s=6, color=COLORS[method], alpha=.25)
                ax.set_yscale("log")
            elif kind == "spectra":
                f = result["problem"]["frequencies"]
                ax.plot(f, result["target_spectrum"], color="black", lw=.9, label="Target")
                ax.plot(f, result["best_spectrum"], color=COLORS[method], lw=.8, alpha=.85, label="Best found")
                ax.text(.97, .94, f"RMSE {result['spectrum_rmse']:.4f}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=9)
                ax.set_ylim(bottom=0)
            else:
                y = primary_history(run)
                x = [e["elapsed_seconds"] for e in run["events"]] if kind == "time" else np.arange(1, len(y)+1)
                ax.step(x, y, where="post", color=COLORS[method], lw=1.8)
                ax.text(.96, .07, f"Final {y[-1]:.4f} | {run['metadata']['elapsed_seconds']:.1f} s",
                        transform=ax.transAxes, ha="right", fontsize=9)
                ax.set_ylim(lo-padding, hi+padding)
            style_axis(ax)
            if kind != "mse":
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if i == len(methods)-1:
                ax.set_xlabel({"spectra": "Frequency", "time": "Elapsed seconds", "evaluations": "Objective evaluations", "mse": "Objective evaluations"}[kind])
    titles = {"spectra": "All 24 trials: target (black) and best-found spectra\nVertical scales vary by panel; f-sum failures have no saved spectrum",
              "evaluations": f"All 24 trials: best {primary_label(runs)} versus objective evaluations\nCommon vertical scale; f-sum failures are explicitly marked",
              "time": f"All 24 trials: best {primary_label(runs)} versus elapsed time\nCommon axes; elapsed time includes signature construction",
              "mse": "Analysis only: original full-spectrum MSE (never used for selection)\nLine = MSE at the peak-loss incumbent; dots = evaluated candidates"}
    fig.suptitle(titles[kind], fontsize=16)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"all_{kind}.{extension}", dpi=150)
    plt.close(fig)


def seed_comparison(runs, seeds, output):
    fig, axes = plt.subplots(2, len(seeds), figsize=(16, 9), sharey=True, layout="constrained")
    for j, seed in enumerate(seeds):
        for run in runs:
            if run["seed"] != seed or run["result"] is None:
                continue
            y = primary_history(run)
            color = COLORS[run["method"]]
            axes[0, j].step(np.arange(1, len(y)+1), y, where="post", color=color, lw=1.6,
                            label=LABELS[run["method"]])
            axes[1, j].step([e["elapsed_seconds"] for e in run["events"]], y,
                            where="post", color=color, lw=1.6)
        axes[0, j].set(title=f"Seed {seed}", xlabel="Objective evaluations")
        axes[1, j].set(xlabel="Elapsed seconds")
        for i in range(2):
            style_axis(axes[i, j])
            if j == 0:
                axes[i, j].set_ylabel(f"Best {primary_label(runs)}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9)
    fig.suptitle("All successful runs by seed | f-sum failed on all three seeds", fontsize=16)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"comparison_by_seed.{extension}", dpi=160)
    plt.close(fig)


def timing_comparison(runs, output):
    labels = [f"{LABELS[r['method']]} / {r['seed']}" for r in runs]
    parts = {"Objective evaluations": [], "Signatures": [], "Distance calls": [], "Other run work": []}
    failed = []
    for run in runs:
        result, wall = run["result"], run["metadata"]["elapsed_seconds"]
        objective = result["diagnostics"]["objective_total_seconds"] if result else 0
        signature = result["diagnostics"]["distance"]["signature_seconds"] if result else 0
        distance = result["diagnostics"]["distance"]["distance_seconds"] if result else 0
        remainder = wall-objective-signature-distance
        if remainder < -1e-6:
            raise ValueError("nested timing categories exceed recorded wall time")
        for key, value in zip(parts, (objective, signature, distance, max(0, remainder))):
            parts[key].append(value)
        failed.append(result is None)
    fig, ax = plt.subplots(figsize=(13, 12), layout="constrained")
    left = np.zeros(len(runs))
    for (label, values), color in zip(parts.items(), ("#4c78a8", "#f58518", "#54a24b", "#bab0ac")):
        ax.barh(np.arange(len(runs)), values, left=left, label=label, color=color)
        left += values
    for i, is_failed in enumerate(failed):
        if is_failed:
            ax.text(left[i]+2, i, "FAILED before objective scoring", va="center", fontsize=9, color="#a52828")
    ax.set(yticks=np.arange(len(runs)), yticklabels=labels, xlabel="Recorded run wall time (seconds)",
           title="All 24 trials: non-overlapping timing breakdown\nOther = target generation, verification, plotting and remaining run work")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.2)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"timing_breakdown.{extension}", dpi=160)
    plt.close(fig)


def plot_all(root, output=None):
    started = time.perf_counter()
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root / "plots" / "all_runs"
    output.mkdir(parents=True, exist_ok=False)
    (output / "individual").mkdir()
    runs = load_runs(root)
    methods = [method for method in LABELS if any(r["method"] == method for r in runs)]
    seeds = sorted({r["seed"] for r in runs})
    # Keep rows stable across plots and place seeds next to each other in the PDF.
    runs.sort(key=lambda run: (methods.index(run["method"]), run["seed"]))
    if len({r["target_index"] for r in runs}) != 1:
        raise ValueError("plot one target suite at a time")
    records = []
    with PdfPages(output / "all_24_runs.pdf") as pdf:
        for page, run in enumerate(runs, 1):
            clock = time.perf_counter()
            fig = individual_figure(run)
            png = f"individual/{run['name']}.png"
            fig.savefig(output / png, dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
            records.append({"page": page, "run": run["name"], "method": run["method"], "seed": run["seed"],
                            "status": run["metadata"]["status"], "png": png,
                            "rmse": run["result"]["spectrum_rmse"] if run["result"] else None,
                            "objective_loss": run["result"]["best_objective"] if run["result"] else None,
                            "recorded_wall_seconds": run["metadata"]["elapsed_seconds"],
                            "plot_seconds": time.perf_counter()-clock})
            print(f"Plotted {page}/{len(runs)}: {run['name']} ({records[-1]['status']})", flush=True)
        assert pdf.get_pagecount() == len(runs)
    for kind in ("evaluations", "time", "spectra"):
        small_multiples(runs, methods, seeds, kind, output)
    if any(is_peak(run) for run in runs):
        small_multiples(runs, methods, seeds, "mse", output)
    seed_comparison(runs, seeds, output)
    timing_comparison(runs, output)
    write_csv(output / "plot_index.csv", records)
    lines = ["# All descriptor trials", "", "Plots use saved data only; no physics or optimization was rerun.", "",
             f"{len(runs)} trials: {sum(r['result'] is not None for r in runs)} completed, "
             f"{sum(r['result'] is None for r in runs)} failed. Each PDF page contains one trial.", "",
             "- [Every run: PDF](all_24_runs.pdf)", "- [Loss by evaluations](all_evaluations.png)",
             "- [Loss by time](all_time.png)", "- [All spectra](all_spectra.png)",
             "- [Methods compared within each seed](comparison_by_seed.png)",
             "- [Timing breakdown](timing_breakdown.png)", "",
             "Individual successful-run plots show candidate/best RMSE, target/best spectra, and both geometries. "
             "Failed runs have explicit failure cards instead of fabricated curves. "
             "Spectra use the saved 6,001-frequency grid; vertical scales vary across spectrum panels.", "",
             "| PDF page | Method | Seed | Status | Final RMSE | Individual plot |", "|---:|---|---:|---|---:|---|"]
    if any(is_peak(run) for run in runs):
        lines.insert(8, "- [Original MSE, analysis only](all_mse.png)")
        lines.insert(9, "Peak loss drove every optimization decision. MSE is an analysis-only diagnostic.")
    for row in records:
        rmse = f"{row['rmse']:.6f}" if row["rmse"] is not None else "—"
        lines.append(f"| {row['page']} | {LABELS[row['method']]} | {row['seed']} | {row['status']} | {rmse} | [Open]({row['png']}) |")
    (output / "INDEX.md").write_text("\n".join(lines)+"\n")
    sources = {}
    for run in runs:
        for name in ("results.json", "metadata.json", "config.json", "evaluations.jsonl"):
            file = root / "trials" / run["name"] / name
            if file.exists():
                sources[str(file.relative_to(root))] = hashlib.sha256(file.read_bytes()).hexdigest()
    shutil.copyfile(__file__, output / "plotting_source.py")
    metadata = {"generated_utc": datetime.now(timezone.utc).isoformat(), "suite": str(root),
                "plot_seconds": time.perf_counter()-started, "trial_count": len(runs),
                "pdf_pages": len(runs), "completed": sum(r["result"] is not None for r in runs),
                "failed": sum(r["result"] is None for r in runs), "matplotlib": matplotlib.__version__,
                "numpy": np.__version__, "source_sha256": sources, "forward_evaluations": 0,
                "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    checksums = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "checksums.json").write_text(json.dumps(checksums, indent=2)+"\n")
    print(f"Plots saved to {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, help="new output directory; existing directories are preserved")
    args = parser.parse_args()
    plot_all(args.suite, args.output)


if __name__ == "__main__":
    main()
