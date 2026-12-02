"""Plot evaluation loss, spectra, and target/best electron configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _plot_positions(figure, location, positions, problem, *, title, color):
    dimensions = problem["n_dimensions"]
    axis = figure.add_subplot(location, projection="3d" if dimensions == 3 else None)
    axis.set_title(title)
    if positions is None:
        text = axis.text2D if dimensions == 3 else axis.text
        text(0.5, 0.5, "Target coordinates were not supplied\n(spectrum-only target)",
             ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        return axis
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (dimensions, problem["n_points"]) or not np.isfinite(positions).all():
        raise ValueError("invalid stored electron configuration")
    if dimensions not in (1, 2, 3):
        axis.text(0.5, 0.5, f"Configuration has {dimensions} dimensions\nSee coordinates in the JSON output",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        return axis
    bounds = np.asarray(problem["bounds"], dtype=float)
    spacing = problem.get("grid_spacing")
    if dimensions == 1:
        axis.scatter(positions[0], np.zeros(positions.shape[1]), s=70, c=color, edgecolors="black", linewidths=0.4)
        axis.set(xlabel="Coordinate 1", yticks=[], ylim=(-0.5, 0.5))
    elif dimensions == 2:
        if spacing is not None:
            axes = [np.arange(int(np.floor(np.nextafter(bound / spacing, np.inf))) + 1) * spacing for bound in bounds]
            if len(axes[0]) * len(axes[1]) <= 2500:
                grid = np.meshgrid(*axes, indexing="ij")
                axis.scatter(grid[0].ravel(), grid[1].ravel(), s=4, color="lightgray", zorder=1)
        axis.scatter(positions[0], positions[1], s=65, c=color, edgecolors="black", linewidths=0.4, zorder=3)
        axis.set(xlabel="Coordinate 1", ylabel="Coordinate 2")
        axis.set_aspect("equal", adjustable="box")
    else:
        axis.scatter(*positions, s=45, c=color, edgecolors="black", linewidths=0.3)
        axis.set(xlabel="Coordinate 1", ylabel="Coordinate 2", zlabel="Coordinate 3")
        axis.set_box_aspect(np.maximum(bounds, 0.05))
    for dimension, setter in enumerate((axis.set_xlim, axis.set_ylim, getattr(axis, "set_zlim", None))[:dimensions]):
        padding = max(bounds[dimension] * 0.04, (spacing or 0) * 0.5, 0.01)
        setter(-padding, bounds[dimension] + padding)
    axis.grid(alpha=0.2)
    return axis


def plot_result(result, output_path):
    """Save a four-panel summary. Electron labels are intentionally not matched."""
    history = np.asarray(result["best_objective_history"], dtype=float)
    raw = result.get("objective_loss_history")
    if raw is not None and len(raw) != len(history):
        raise ValueError("raw and best-objective histories must have the same length")
    problem = result["problem"]
    peak_objective = result.get("objective", {}).get("type") == "peaks"
    frequencies = np.asarray(problem["frequencies"])
    target, best = np.asarray(result["target_spectrum"]), np.asarray(result["best_spectrum"])
    if target.shape != frequencies.shape or best.shape != frequencies.shape:
        raise ValueError("spectrum arrays must have one value per frequency")
    figure = plt.figure(figsize=(12, 9), constrained_layout=True)
    reason = result.get("stop_reason", "unknown").replace("_", " ")
    figure.suptitle(f"FastMap grid search — {reason}", fontsize=14)

    loss_axis = figure.add_subplot(221)
    iterations = np.arange(1, len(history) + 1)
    if raw is not None:
        loss_axis.plot(iterations, raw, "o-", markersize=3, linewidth=0.8, alpha=0.5,
                       color="tab:blue", label="Evaluated candidate loss")
    loss_axis.step(iterations, history, where="post", linewidth=2, color="tab:orange", label="Best so far")
    events = result.get("diagnostics", {}).get("evaluation_history", [])
    last_round = None
    boundaries = []
    for row in events:
        if row["round"] != last_round:
            boundaries.append((row["evaluation"], row["round"]))
            last_round = row["round"]
    if len(boundaries) <= 20:
        for evaluation, round_number in boundaries:
            loss_axis.axvline(evaluation, linestyle=":", color="gray", alpha=0.3)
            loss_axis.text(evaluation, 0.98, f"r{round_number}", transform=loss_axis.get_xaxis_transform(),
                           va="top", fontsize=8, color="gray")
    title = "Loss per objective evaluation" if raw is not None else "Best loss (raw losses absent from this older result)"
    loss_axis.set(xlabel="Objective evaluation", ylabel="Peak assignment loss" if peak_objective else "Full-spectrum MSE", title=title)
    loss_axis.legend(loc="best")
    loss_axis.grid(alpha=0.2)

    spectrum_axis = figure.add_subplot(222)
    order = np.argsort(frequencies, kind="stable")
    spectrum_axis.plot(frequencies[order], target[order], color="black", linewidth=1.7, label="Target")
    spectrum_axis.plot(frequencies[order], best[order], "--", color="tab:blue", linewidth=1.5, label="Best found")
    spectrum_axis.set(xlabel="Frequency", ylabel="FirstEELS",
                      title=f"Final spectrum versus target (diagnostic RMSE={result['spectrum_rmse']:.4g})")
    spectrum_axis.legend()
    spectrum_axis.grid(alpha=0.2)

    _plot_positions(figure, 223, result.get("target_positions"), problem,
                    title="Target electron configuration", color="tab:orange")
    _plot_positions(figure, 224, result["best_positions"], problem,
                    title=f"Best found electron configuration ({problem['n_points']} electrons)", color="tab:blue")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return Path(output_path)


def plot_run_directory(output_directory, output_path=None):
    """Regenerate the four-panel plot using only a saved run directory."""
    directory = Path(output_directory).expanduser().resolve()
    result_path = directory / "results.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"run results not found: {result_path}")
    output = Path(output_path) if output_path is not None else directory / "summary.png"
    if output.resolve() == result_path:
        raise ValueError("plot path must differ from results.json")
    return plot_result(json.loads(result_path.read_text(encoding="utf-8")), output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    args = parser.parse_args(argv)
    if args.input.is_dir():
        output = plot_run_directory(args.input, args.output)
        print(f"Wrote {output}")
        return 0
    output = args.output or args.input.with_suffix(".png")
    if output.resolve() == args.input.resolve():
        parser.error("plot output must differ from the input JSON path")
    plot_result(json.loads(args.input.read_text()), output)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def plot_trial(folder):
    """Plot canonical saved results using evaluations for progress axes."""
    import csv
    blue,orange = "#0072B2","#E87722"
    folder=Path(folder)
    cfg=json.loads((folder/'config.json').read_text())
    event_file=folder/'evaluations.jsonl'
    rows=[]
    if event_file.exists():
        with event_file.open() as events:
            for line in events:
                row=json.loads(line)
                rows.append({k:v for k,v in row.items() if not isinstance(v,(list,dict))})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    label='Peak loss' if cfg['problem'].get('objective',{}).get('type','mse')=='peaks' else 'Spectrum MSE'
    if rows:
        x=[r['evaluation'] for r in rows]
        axes[0,0].step(x,[r['best_objective'] for r in rows],where='post',color=orange)
        axes[1,1].step(x,[r['incumbent_spectrum_mse'] for r in rows],where='post',color=blue,label='Selected candidate MSE')
        if rows[0].get('incumbent_peak_recall') is not None:
            recall=axes[1,1].twinx();recall.step(x,[r['incumbent_peak_recall'] for r in rows],color=orange,where='post');recall.set(ylabel='Strict recall',ylim=(0,1))
        with (folder/'evaluations.csv').open('w',newline='') as stream:
            fields=list(dict.fromkeys(k for row in rows for k,v in row.items() if not isinstance(v,(dict,list))))
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows([{k:v for k,v in row.items() if k in fields} for row in rows])
    else:
        # Continuous reconstruction retains its iteration-based acceptance history.
        result=json.loads((folder/'results.json').read_text())
        history=result.get('diagnostics',{}).get('result',{}).get('history',[])
        axes[0,0].plot(range(1,len(history)+1),[row['mse_after'] for row in history])
    axes[0,0].set(xlabel='Unique objective evaluations' if rows else 'Reconstruction iteration',ylabel=label)
    axes[1,1].set(xlabel='Unique objective evaluations',ylabel='Spectrum MSE (analysis when peaks selected)')
    with np.load(folder/'best.npz') as a:
        axes[0,1].plot(a['frequencies'],a['target_spectrum'],color=orange,label='Target')
        axes[0,1].plot(a['frequencies'],a['spectrum'],color=blue,label='Selected');axes[0,1].legend()
        for key,marker,name in [('target_positions','x','Target'),('positions','o','Selected')]:
            pos=a[key]
            if pos.size:axes[1,0].scatter(pos[0],pos[1] if len(pos)>1 else np.zeros(pos.shape[1]),marker=marker,color=orange if key=='target_positions' else blue,label=name)
    axes[0,1].set(xlabel='Frequency',ylabel='FirstEELS');axes[1,0].set(xlabel='x',ylabel='y (first two coordinates)',aspect='equal');axes[1,0].legend()
    for axis in fig.axes:
        axis.xaxis.label.set_color('black');axis.yaxis.label.set_color('black')
        axis.tick_params(axis='both',colors='black')
        for spine in axis.spines.values():spine.set_color('black')
        axis.grid(alpha=.15)
    for extension in ['png','pdf']:fig.savefig(folder/f'summary.{extension}',dpi=150)
    plt.close(fig)
    return folder/'summary.png'
