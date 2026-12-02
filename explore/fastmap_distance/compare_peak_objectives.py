"""Compare saved MSE-selected and peak-selected final geometries, without physics calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from problems.plasmon.problem import PlasmonProblem
from .descriptor_study import write_csv
from .plot_descriptor_runs import LABELS


def compare(root):
    root = Path(root).resolve()
    config = json.loads((root / "config.json").read_text())
    previous = Path(config["previous_suite"]).resolve()
    output = root / "objective_comparison"
    output.mkdir(exist_ok=False)
    rows, statuses, hashes = [], [], {}
    for entry in json.loads((root / "schedule.json").read_text()):
        new_path = root / "trials" / entry["name"] / "results.json"
        old_path = previous / "trials" / entry["name"] / "results.json"
        statuses.append({"run": entry["name"], "new_result": new_path.exists(), "old_result": old_path.exists()})
        if not new_path.exists() or not old_path.exists():
            continue
        new, old = [json.loads(p.read_text()) for p in (new_path, old_path)]
        if new.get("objective", {}).get("type") != "peaks" or old.get("objective", {"type": "mse"})["type"] != "mse":
            raise ValueError("comparison requires peak-selected versus MSE-selected runs")
        np.testing.assert_allclose(new["target_spectrum"], old["target_spectrum"], rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(new["problem"]["frequencies"], old["problem"]["frequencies"])
        problem = PlasmonProblem.from_config(new["problem"])
        new_metrics, old_metrics = [problem.score_spectrum(r["best_spectrum"]) for r in (new, old)]
        np.testing.assert_allclose(new_metrics["objective"], new["best_objective"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(old_metrics["spectrum_mse"], old["best_objective"], rtol=1e-10, atol=1e-12)
        row = {"method": entry["method"], "seed": entry["seed"], "run": entry["name"],
               "old_peak_loss": old_metrics["objective"], "new_peak_loss": new_metrics["objective"],
               "old_analysis_mse": old_metrics["spectrum_mse"], "new_analysis_mse": new_metrics["spectrum_mse"],
               "peak_loss_change": new_metrics["objective"]-old_metrics["objective"],
               "mse_change": new_metrics["spectrum_mse"]-old_metrics["spectrum_mse"]}
        for prefix, metrics in (("old", old_metrics), ("new", new_metrics)):
            for key in ("candidate_peak_count", "target_peak_count", "peak_recall", "peak_precision",
                        "mean_assigned_frequency_error", "peak_frequency_loss", "peak_height_loss",
                        "peak_width_loss", "missing_peak_penalty", "extra_peak_penalty"):
                row[f"{prefix}_{key}"] = metrics[key]
        rows.append(row)
        hashes[entry["name"]] = {"new": hashlib.sha256(new_path.read_bytes()).hexdigest(),
                                "old": hashlib.sha256(old_path.read_bytes()).hexdigest()}
    write_csv(output / "paired_runs.csv", rows)
    write_csv(output / "coverage.csv", statuses)
    methods = [m for m in LABELS if any(r["method"] == m for r in rows)]
    aggregates = []
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        result = {"method": method, "paired_runs": len(group),
                  "peak_loss_wins": sum(r["new_peak_loss"] < r["old_peak_loss"] for r in group)}
        for key in ("old_peak_loss", "new_peak_loss", "old_analysis_mse", "new_analysis_mse",
                    "old_candidate_peak_count", "new_candidate_peak_count", "old_peak_recall", "new_peak_recall"):
            result[f"mean_{key}"] = statistics.mean(r[key] for r in group)
        aggregates.append(result)
    write_csv(output / "paired_aggregate.csv", aggregates)
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), layout="constrained")
    x = np.arange(len(methods))
    for ax, key, label in ((axes[0], "peak_loss", "Peak assignment loss (lower is better)"),
                           (axes[1], "analysis_mse", "Original spectrum MSE (analysis only)")):
        for offset, prefix, color, title in ((-.18, "old", "#a5a5a5", "Final geometry selected by old MSE"),
                                               (.18, "new", "#4c78a8", "Final geometry selected by peak loss")):
            means = [a[f"mean_{prefix}_{key}"] for a in aggregates]
            ax.bar(x+offset, means, width=.34, color=color, label=title)
            for i, method in enumerate(methods):
                values = [r[f"{prefix}_{key}"] for r in rows if r["method"] == method]
                ax.scatter(i+offset+np.linspace(-.06, .06, len(values)), values, color="black", s=18, zorder=3)
        ax.set(xticks=x, xticklabels=[LABELS[m] for m in methods], ylabel=label)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9)
    fig.suptitle("Paired final geometries under the two objectives\nBars: mean across seeds; dots: individual seeds. MSE never enters the new optimization score.", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"paired_objectives.{extension}", dpi=160)
    plt.close(fig)
    # Use the independently computed fine-grid arrays to expose linewidth-scale
    # errors that can disappear visually on a full 0.1-30 frequency axis.
    fine_cases = [json.loads(path.read_text()) for path in sorted(root.glob("fine_*.json"))
                  if "fine_objective_metrics" in json.loads(path.read_text())]
    if fine_cases:
        fig, axes = plt.subplots(len(fine_cases), 4, figsize=(16, 3.5*len(fine_cases)),
                                 squeeze=False, layout="constrained")
        for row_index, case in enumerate(fine_cases):
            metrics = case["fine_objective_metrics"]
            strongest = sorted(enumerate(metrics["target_peaks"]), key=lambda item: item[1]["prominence"], reverse=True)[:4]
            assignments = {a["target"]: a["candidate"] for a in metrics["assignments"]}
            entry = next(r for r in rows if r["run"] == case["run"])
            with np.load(root/f"fine_{case['run']}.npz") as archive:
                frequency, target, best = archive["frequencies"], archive["target"], archive["best"]
            for col, (index, peak) in enumerate(strongest):
                ax = axes[row_index, col]
                center = peak["frequency"]
                window = np.abs(frequency-center) <= .2
                ax.plot(frequency[window], target[window], color="black", lw=1.5, label="Target")
                ax.plot(frequency[window], best[window], color="#4c78a8", lw=1.4, label="Peak-selected fit")
                ax.axvline(center, color="black", ls=":", alpha=.4)
                if index in assignments:
                    error = metrics["candidate_peaks"][assignments[index]]["frequency"] - center
                    annotation = f"Assigned peak Δf = {error:+.4f}"
                    if abs(error) > .2:
                        annotation += "\n(outside this window)"
                else:
                    annotation = "Target peak unmatched"
                ax.text(.97, .94, annotation, ha="right", va="top", transform=ax.transAxes, fontsize=9)
                ax.set(title=f"Target frequency {center:.4f}", xlabel="Frequency", ylim=(0, None))
                ax.grid(alpha=.2)
                if col == 0:
                    ax.set_ylabel(f"{LABELS[entry['method']]} / seed {entry['seed']}\nFirstEELS")
                if row_index == 0 and col == 0:
                    ax.legend(fontsize=9, loc="upper left")
        fig.suptitle("Fine-grid peak closeups: four strongest target peaks\nOptimization used all significant peaks. Raw amplitudes; windows are ±0.2 frequency units; γ = 0.01.", fontsize=14)
        for extension in ("png", "pdf"):
            fig.savefig(output/f"peak_closeups.{extension}", dpi=180)
        plt.close(fig)
    text = ["# Paired objective comparison", "", f"Compared {len(rows)} paired successful runs. "
            f"Peak loss improved in {sum(r['peak_loss_change'] < 0 for r in rows)} pairs.", "",
            "Both final geometries are rescored under the same peak settings and target. This compares "
            "the old MSE-selected final geometry with the new peak-selected final geometry. Per-evaluation "
            "spectra from the old search were not stored, so this does not identify the best peak loss "
            "anywhere along the old trajectory. The original MSE values remain analysis-only.", "",
            "| Distance | Mean old peak loss | Mean new peak loss | Mean old MSE | Mean new MSE |", "|---|---:|---:|---:|---:|"]
    for row in aggregates:
        text.append(f"| {LABELS[row['method']]} | {row['mean_old_peak_loss']:.6f} | {row['mean_new_peak_loss']:.6f} | "
                    f"{row['mean_old_analysis_mse']:.6f} | {row['mean_new_analysis_mse']:.6f} |")
    text += ["", "[Comparison plot](paired_objectives.png) · [Every paired result](paired_runs.csv)", "",
             "No forward evaluations were used for this comparison. Peak counts, precision/recall "
             "and all loss components are also recorded in paired_runs.csv. Failed f-sum trials "
             "are retained in coverage.csv rather than assigned fabricated values."]
    if fine_cases:
        text += ["", "[Fine-grid peak closeups](peak_closeups.png) show the four strongest target peaks, "
                 "with signed assigned-frequency errors. These expose offsets hidden by broad-band plots. "
                 "They do not replace the objective, which used all significant target peaks."]
    (output / "REPORT.md").write_text("\n".join(text)+"\n")
    shutil.copyfile(__file__, output / "comparison_source.py")
    (output / "metadata.json").write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(),
        "previous_suite": str(previous), "new_suite": str(root), "forward_evaluations": 0,
        "input_sha256": hashes, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2)+"\n")
    print(f"Comparison saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    compare(parser.parse_args().suite)
