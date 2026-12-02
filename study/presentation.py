"""Regenerate README figures from a compact saved optimization example.

Run from the repository root: python -m study.presentation
Only forward verification and plotting are performed; no optimization is started.
"""
from pathlib import Path
import argparse
import json
import math
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import torch

from problem import PlasmonProblem
from artifacts import write_json

ROOT = Path(__file__).resolve().parents[1]
BLUE = '#0072B2'
ORANGE = '#E87722'


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 12,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'axes.edgecolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.prop_cycle': plt.cycler(color=[BLUE, ORANGE]),
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'grid.color': BLUE, 'grid.alpha': .12,
        'legend.edgecolor': BLUE, 'legend.facecolor': 'white',
        'svg.fonttype': 'none', 'svg.hashsalt': 'plasmon-presentation',
    })


def positions_axis(axis, bounds, spacing):
    axis.set(xlabel='x (model units)', ylabel='y (model units)',
             xlim=(-.025, bounds[0]+.025), ylim=(-.025, bounds[1]+.025),
             aspect='equal')
    axis.xaxis.set_major_locator(MultipleLocator(.2))
    axis.yaxis.set_major_locator(MultipleLocator(.2))
    axis.xaxis.set_minor_locator(MultipleLocator(spacing))
    axis.yaxis.set_minor_locator(MultipleLocator(spacing))
    axis.grid(which='both', linewidth=.65)
    axis.set_axisbelow(True)


def spectrum_axis(axis, frequencies):
    axis.set(xlabel='Frequency (model units)', ylabel='FirstEELS (a.u.)',
             xlim=(frequencies[0], frequencies[-1]), ylim=(0, None))
    axis.grid(linewidth=.7)


def legend(axis, **kwargs):
    return axis.legend(frameon=False, fontsize=10, **kwargs)


def save(figure, output, name):
    # Keep presentation constraints explicit when figures are regenerated.
    assert figure._suptitle is None
    for axis in figure.axes:
        assert not axis.get_title()
        assert axis.get_xlabel() and axis.get_ylabel()
        assert all(line.get_color() in (BLUE, ORANGE) for line in axis.lines)
    for extension in ('png', 'svg'):
        metadata = {'Creator': None, 'Date': None} if extension == 'svg' else None
        figure.savefig(output/f'{name}.{extension}', dpi=220, bbox_inches='tight', metadata=metadata)
    plt.close(figure)


def rotate_quarter_turn(positions, turns, bounds):
    if bounds[0] != bounds[1]:
        raise ValueError('Quarter-turn illustration requires a square domain')
    center = np.asarray(bounds)[:, None]/2
    matrices = (np.eye(2), np.array([[0, -1], [1, 0]]),
                -np.eye(2), np.array([[0, 1], [-1, 0]]))
    return center + matrices[turns] @ (positions-center)


def build_figures(example, output):
    started = time.perf_counter()
    example, output = Path(example), Path(output)
    cfg = json.loads((example/'config.json').read_text())
    metadata = json.loads((example/'metrics.json').read_text())
    with np.load(example/'data.npz', allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    target, achieved = arrays['target_positions'], arrays['positions']
    frequencies, target_spectrum = arrays['frequencies'], arrays['target_spectrum']
    problem = PlasmonProblem.from_config(cfg['problem'])
    if problem.n_dimensions != 2:
        raise ValueError('Presentation example must be two-dimensional')
    output.mkdir(parents=True, exist_ok=True)
    style()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(cfg['run']['threads'])
    try:
        # Verify saved spectra through the current shared backend.
        check_started = time.perf_counter()
        np.testing.assert_allclose(problem.spectrum(target), target_spectrum, rtol=2e-9, atol=2e-11)
        np.testing.assert_allclose(problem.spectrum(achieved), arrays['spectrum'], rtol=2e-9, atol=2e-11)
        problem.target_spectrum = tuple(target_spectrum)
        metrics = problem.score_spectrum(arrays['spectrum'])
        np.testing.assert_allclose(metrics['objective'], metadata['metrics']['loss'], rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(arrays['best_loss'], np.minimum.accumulate(arrays['loss']))
        assert len(arrays['evaluations']) == metadata['evaluations']
        assert arrays['best_loss'][-1] == metrics['objective']
        verification_seconds = time.perf_counter()-check_started

        figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.4),
                                    gridspec_kw={'width_ratios': [1, 1.7]}, layout='constrained')
        positions_axis(axes[0], problem.bounds, problem.grid_spacing)
        axes[0].scatter(*target, s=58, color=BLUE, label='10 electrons', zorder=3)
        axes[1].plot(frequencies, target_spectrum, color=ORANGE, linewidth=2)
        spectrum_axis(axes[1], frequencies)
        save(figure, output, 'positions_and_spectrum')

        figure, axes = plt.subplots(3, 2, figsize=(11.6, 11.2),
                                    gridspec_kw={'width_ratios': [1, 1.7]}, layout='constrained')
        rotation_checks = []
        before = np.linalg.norm(target.T[:, None]-target.T[None, :], axis=-1)
        for row, turns in enumerate((1, 2, 3)):
            rotated = rotate_quarter_turn(target, turns, problem.bounds)
            problem.coordinates(rotated)  # Enforce the same grid, box and occupancy.
            assert not np.allclose(np.sort_complex(target[0]+1j*target[1]),
                                   np.sort_complex(rotated[0]+1j*rotated[1]))
            after = np.linalg.norm(rotated.T[:, None]-rotated.T[None, :], axis=-1)
            np.testing.assert_allclose(after, before, rtol=0, atol=5e-16)
            clock = time.perf_counter()
            rotated_spectrum = problem.spectrum(rotated)
            seconds = time.perf_counter()-clock
            np.testing.assert_allclose(rotated_spectrum, target_spectrum, rtol=2e-9, atol=2e-11)
            rotation_checks.append(dict(angle_degrees=90*turns,
                maximum_absolute_spectrum_error=float(np.max(np.abs(rotated_spectrum-target_spectrum))),
                rmse=float(np.sqrt(np.mean((rotated_spectrum-target_spectrum)**2))),
                forward_seconds=seconds, grid_feasible=True))
            left, right = axes[row]
            positions_axis(left, problem.bounds, problem.grid_spacing)
            left.scatter(*target, s=58, color=BLUE, label='Original', zorder=3)
            left.scatter(*rotated, s=75, facecolors='none', edgecolors=ORANGE,
                         linewidths=1.7, marker='D', label=f'Rotated {90*turns}°', zorder=4)
            legend(left, loc='lower left', bbox_to_anchor=(0, 1.02),
                   ncols=2, borderaxespad=0, columnspacing=1, handletextpad=.4)
            right.plot(frequencies, target_spectrum, color=BLUE, linewidth=2.7, label='Original')
            right.plot(frequencies, rotated_spectrum, color=ORANGE, linewidth=1.6,
                       linestyle='--', label=f'Rotated {90*turns}°')
            spectrum_axis(right, frequencies)
            legend(right, loc='upper left')
        save(figure, output, 'rotation_nonuniqueness')

        figure = plt.figure(figsize=(14, 8.5), layout='constrained')
        grid = figure.add_gridspec(2, 4, height_ratios=[1, .78])
        original_ax = figure.add_subplot(grid[0, 0])
        achieved_ax = figure.add_subplot(grid[0, 1])
        spectrum_ax = figure.add_subplot(grid[0, 2:])
        loss_ax = figure.add_subplot(grid[1, :])
        for axis, points, color, label in [
                (original_ax, target, ORANGE, 'Target layout'),
                (achieved_ax, achieved, BLUE, 'Achieved layout')]:
            positions_axis(axis, problem.bounds, problem.grid_spacing)
            axis.scatter(*points, s=55, color=color, label=label, zorder=3)
            legend(axis, loc='upper left')
        spectrum_ax.plot(frequencies, target_spectrum, color=ORANGE, linewidth=2.1, label='Target spectrum')
        spectrum_ax.plot(frequencies, arrays['spectrum'], color=BLUE, linewidth=1.6,
                         linestyle='--', label='Achieved spectrum')
        spectrum_axis(spectrum_ax, frequencies)
        legend(spectrum_ax, loc='upper left')
        loss_ax.scatter(arrays['evaluations'], arrays['loss'], color=BLUE,
                        s=9, alpha=.24, label='Evaluated layout', rasterized=True)
        loss_ax.step(arrays['evaluations'], arrays['best_loss'], color=ORANGE,
                     linewidth=2.2, where='post', label='Best so far')
        loss_ax.set(xlabel='Unique objective evaluations', ylabel='Peak assignment loss',
                    xlim=(1, int(arrays['evaluations'][-1])), yscale='log')
        loss_ax.grid(linewidth=.7)
        legend(loss_ax, loc='upper right')
        save(figure, output, 'inverse_design_result')
        sites = math.prod(math.floor(math.nextafter(bound/problem.grid_spacing, math.inf))+1
                          for bound in problem.bounds)
        validation = dict(status='passed', grid_sites=sites,
            configuration_counts={str(n): str(math.comb(sites, n)) for n in (10, 20, 30)},
            rotations=rotation_checks, selected_peak_loss=metrics['objective'],
            matched_target_peaks=metrics['matched_peaks_within_tolerance'],
            target_peak_count=metrics['target_peak_count'],
            source_run=metadata['source_run'], verification_seconds=verification_seconds,
            generation_seconds=time.perf_counter()-started,
            presentation=dict(data_colors=[BLUE, ORANGE], axes_color='black', label_color='black', tick_color='black', plot_titles=False, all_axes_labeled=True))
        write_json(output/'validation.json', validation)
        return validation
    finally:
        torch.set_num_threads(previous_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', type=Path, default=ROOT/'study/examples/readme_run')
    parser.add_argument('--output', type=Path, default=ROOT/'docs/figures')
    args = parser.parse_args()
    print(json.dumps(build_figures(args.example, args.output), indent=2))


if __name__ == '__main__':
    main()
