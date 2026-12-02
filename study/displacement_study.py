"""Reproduce the explore notebook's 12 single-electron displacement spectra."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import torch

from paired_response import PairedResponse
from forward import forward_pass
from objectives import PeakObjective

DIRECTIONS = {'Left': (-1, 0), 'Right': (1, 0), 'Up': (0, 1), 'Down': (0, -1)}


def legal(points, bounds, spacing):
    return (np.isfinite(points).all() and np.all(points >= -1e-12)
        and np.all(points <= np.array(bounds)[:, None] + 1e-12)
        and np.allclose(points / spacing, np.rint(points / spacing), rtol=0, atol=1e-9)
        and len(np.unique(np.rint(points / spacing).T, axis=0)) == points.shape[1])


def configurations(config):
    bounds, spacing = np.array(config['bounds']), config['grid_spacing']
    extent = np.rint(bounds / spacing).astype(int)
    if not np.allclose(extent * spacing, bounds, rtol=0, atol=1e-12):
        raise ValueError('Bounds must be multiples of the grid spacing')
    sites = np.random.default_rng(config['seed']).choice(np.prod(extent + 1), config['n_points'], replace=False)
    baseline = np.array(np.unravel_index(sites, tuple(extent + 1))) * spacing
    eligible = []
    for index in range(config['n_points']):
        moves = []
        for delta in DIRECTIONS.values():
            for step in config['steps']:
                moved = baseline.copy()
                moved[:, index] += step * spacing * np.array(delta)
                moves.append(moved)
        if all(legal(moved, bounds, spacing) for moved in moves):
            eligible.append(index)
    if not eligible:
        raise ValueError('No electron has every requested legal move; baseline was not resampled')
    index = config.get('electron_index')
    if index is None:
        index = int(np.random.default_rng(config['seed'] + 1).choice(eligible))
    if index not in eligible:
        raise ValueError('Selected electron does not have all requested legal moves')
    records = [{'name': 'Original', 'direction': 'Original', 'steps': 0, 'positions': baseline}]
    for direction, delta in DIRECTIONS.items():
        for step in config['steps']:
            moved = baseline.copy()
            moved[:, index] += step * spacing * np.array(delta)
            assert legal(moved, bounds, spacing)
            assert np.count_nonzero(np.any(np.abs(moved - baseline) > 1e-12, axis=0)) == 1
            records.append({'name': f'{direction}_{step}', 'direction': direction, 'steps': step, 'positions': moved})
    return records, index, eligible


def make_plots(config, records, electron, frequencies, spectra, rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    baseline = records[0]['positions']
    ymax = float(np.max(spectra)) * 1.06
    colors = ['#0072b2', '#d55e00', '#009e73']

    def panel(ax_position, ax_spectrum, i):
        record, points = records[i], records[i]['positions']
        color = '#222222' if i == 0 else colors[(record['steps'] - 1) % len(colors)]
        other = np.arange(config['n_points']) != electron
        ax_position.scatter(*points[:, other], s=30, c='#666666')
        ax_position.scatter(*baseline[:, electron], s=90, facecolor='none', edgecolor='black', zorder=4)
        ax_position.scatter(*points[:, electron], s=42, c=color, zorder=5)
        if i:
            ax_position.annotate('', xy=points[:, electron], xytext=baseline[:, electron],
                arrowprops={'arrowstyle': '->', 'lw': 1.3, 'color': color})
        ax_position.set(xlim=(-.03, config['bounds'][0] + .03), ylim=(-.03, config['bounds'][1] + .03),
            aspect='equal', xlabel='x', ylabel='y', title=record['name'].replace('_', ': ') + (' step(s)' if i else ''))
        if i:
            ax_spectrum.plot(frequencies, spectra[0], '--', color='#777777', lw=.8, alpha=.8, label='Original')
        ax_spectrum.plot(frequencies, spectra[i], c=color, lw=.9, label='This layout')
        ax_spectrum.set(xlim=config['frequency_range'], ylim=(0, ymax), xlabel='Frequency', ylabel='FirstEELS',
            title=f"{rows[i]['forward_seconds']:.3f} s forward | RMSE {rows[i]['RMSE_vs_original']:.3f}")
        ax_spectrum.legend(fontsize=8)
        for ax in [ax_position, ax_spectrum]:
            ax.grid(alpha=.18)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), width_ratios=[1, 3.5], layout='constrained')
    panel(*axes, 0)
    fig.suptitle(f"{config['n_points']} electrons | seed {config['seed']} | moving electron {electron}")
    for ext in ['png', 'pdf']:
        fig.savefig(output / f'baseline.{ext}', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(4, 6, figsize=(25, 13),
        gridspec_kw={'width_ratios': [1, 2.7] * 3}, layout='constrained')
    for i in range(1, len(records)):
        row, step = divmod(i - 1, 3)
        panel(axes[row, 2 * step], axes[row, 2 * step + 1], i)
    fig.suptitle(f"Single-electron shifts | 1, 2, 3 grid steps = 0.05, 0.10, 0.15\n"
        f"Frequency {config['frequency_range'][0]}–{config['frequency_range'][1]}, {len(frequencies):,} samples, gamma={config['physical']['gamma']}", fontsize=15)
    for ext in ['png', 'pdf']:
        fig.savefig(output / f'all_shifts.{ext}', dpi=150)
    plt.close(fig)
    with PdfPages(output / 'all_runs.pdf') as pdf:
        for i in range(len(records)):
            fig, axes = plt.subplots(1, 2, figsize=(14, 4), width_ratios=[1, 3.5], layout='constrained')
            panel(*axes, i)
            fig.suptitle(f"{records[i]['name']} | electron {electron} | each move starts from the same original layout")
            pdf.savefig(fig)
            plt.close(fig)
    for direction in DIRECTIONS:
        fig, axes = plt.subplots(3, 2, figsize=(13, 10),
            gridspec_kw={'width_ratios': [1, 3.5]}, layout='constrained')
        selected = [i for i, record in enumerate(records) if record['direction'] == direction]
        for row, i in enumerate(selected):
            panel(*axes[row], i)
        fig.suptitle(f"{direction}: electron {electron} displaced by 1, 2, 3 grid steps")
        for ext in ['png', 'pdf']:
            fig.savefig(output / f'{direction.lower()}.{ext}', dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4), layout='constrained')
    x = np.arange(len(rows))
    ax.bar(x, [r['forward_seconds'] for r in rows], label='Forward compute', color='#0072b2')
    ax.set(xticks=x, xticklabels=[r['name'] for r in rows], ylabel='Seconds', title='Measured per-configuration forward time')
    ax.tick_params(axis='x', rotation=40)
    ax.grid(axis='y', alpha=.2)
    for ext in ['png', 'pdf']:
        fig.savefig(output / f'timings.{ext}', dpi=150)
    plt.close(fig)


def run_study(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.get('torch_threads', 1))
    records, electron, eligible = configurations(config)
    frequencies = np.linspace(*config['frequency_range'], config['frequency_count'])
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    source = output / 'source'
    source.mkdir()
    import paired_response, forward, objectives
    for path in [Path(__file__), Path(paired_response.__file__), Path(forward.__file__), Path(objectives.__file__)]:
        shutil.copy2(path, source / path.name)
    started = time.perf_counter()
    arrays, rows, timings = [], [], []
    check_indices = np.unique(np.linspace(0, len(frequencies) - 1, 65).astype(int))
    checks = []
    try:
        for i, record in enumerate(records):
            clock = time.perf_counter()
            prepared = PairedResponse(record['positions'], config['physical'])
            setup = time.perf_counter() - clock
            values, detail = [], []
            for frequency in frequencies:
                tick = time.perf_counter()
                value, response_seconds, dielectric_seconds = prepared.first_eels(float(frequency))
                values.append(value)
                detail.append((response_seconds, dielectric_seconds, time.perf_counter() - tick))
            seconds = time.perf_counter() - clock
            values, detail = np.asarray(values), np.asarray(detail)
            assert values.shape == frequencies.shape and np.isfinite(values).all()
            arrays.append(values)
            timings.append(detail)
            if i == 0:
                objective = PeakObjective(frequencies, values, config['peak_objective'], gamma=config['physical']['gamma'])
            metrics = objective(values)
            row = {k: v for k, v in record.items() if k != 'positions'}
            row.update(electron_index=electron, displacement=record['steps'] * config['grid_spacing'],
                forward_seconds=seconds, setup_seconds=setup, response_seconds=float(detail[:, 0].sum()),
                dielectric_seconds=float(detail[:, 1].sum()), MSE_vs_original=float(np.mean((values - arrays[0]) ** 2)),
                RMSE_vs_original=float(np.sqrt(np.mean((values - arrays[0]) ** 2))),
                analysis_peak_loss=metrics['objective'], strict_peak_recall=metrics['peak_recall'],
                strict_matches=metrics['matched_peaks_within_tolerance'], detected_peaks=metrics['candidate_peak_count'])
            rows.append(row)
            reference = forward_pass(record['positions'], frequencies[check_indices], **config['physical'])
            expected = np.array([f.first_eels for f in reference.frequency_results])
            np.testing.assert_allclose(values[check_indices], expected, rtol=1e-8, atol=1e-10)
            checks.append({'name': record['name'], 'reference_frequencies_checked': len(check_indices),
                'max_absolute_error': float(np.max(np.abs(expected - values[check_indices])))})
            with (output / 'evaluations.jsonl').open('a') as stream:
                stream.write(json.dumps({**row, 'positions': record['positions'].tolist(),
                    'elapsed_seconds': time.perf_counter() - started, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
            print(f"{record['name']}: {seconds:.3f} s forward", flush=True)
        spectra = np.asarray(arrays)
        np.savez_compressed(output / 'spectra.npz', frequencies=frequencies, spectra=spectra,
            positions=np.array([r['positions'] for r in records]), names=np.array([r['name'] for r in records]),
            frequency_timing_seconds=np.array(timings), electron_index=electron)
        with (output / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        clock = time.perf_counter()
        make_plots(config, records, electron, frequencies, spectra, rows, output)
        plotting_seconds = time.perf_counter() - clock
        metadata = {'status': 'complete', 'electron_index': electron, 'eligible_electrons': eligible,
            'n_configurations': len(records), 'frequency_count': len(frequencies), 'frequency_range': config['frequency_range'],
            'forward_seconds': sum(r['forward_seconds'] for r in rows), 'plotting_seconds': plotting_seconds,
            'wall_seconds': time.perf_counter() - started, 'reference_backend_checks': checks,
            'baseline_sampling': 'unfiltered uniform without replacement; same seed and electron choice as original notebook',
            'torch': torch.__version__, 'numpy': np.__version__}
        (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (output / 'REPORT.md').write_text(
            '# Single-electron displacement spectra\n\n'
            f"{config['n_points']} electrons; seed {config['seed']}; moving electron {electron}. "
            f"One step is {config['grid_spacing']}; each of the12 shifts starts from the same baseline.\n\n"
            f"Frequency range {config['frequency_range']}, {len(frequencies):,} samples; gamma={config['physical']['gamma']}. "
            f"Paired-backend forward compute: {metadata['forward_seconds']:.2f} seconds; full study including plots "
            f"and reference checks: {metadata['wall_seconds']:.2f} seconds. All13 spectra passed reference-backend checks "
            'at65 frequencies each. Peak metrics and MSE are diagnostics only; there is no optimization.\n\n'
            '[All shifts](all_shifts.png) · [Every case, PDF](all_runs.pdf) · [Timing](timings.png) · '
            '[Raw spectra and positions](spectra.npz) · [Summary CSV](summary.csv)\n\n'
            '[Left](left.png) · [Right](right.png) · [Up](up.png) · [Down](down.png)\n')
        return {'output': output, 'rows': rows, 'positions': np.array([r['positions'] for r in records]),
            'spectra': spectra, 'frequencies': frequencies, 'metadata': metadata}
    finally:
        torch.set_num_threads(previous_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('runs/single_electron_displacements.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_study(json.loads(args.config.read_text()), args.output)
    print(json.dumps(result['metadata'], indent=2))


if __name__ == '__main__':
    main()
