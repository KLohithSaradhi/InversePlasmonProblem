"""Plot completed fixed-budget runs from saved spectra and logs only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


TARGET = '#222222'
SELECTED = '#0072b2'
RECALL = '#d55e00'


def load(root):
    folder = root / 'trial'
    result = json.loads((folder / 'results.json').read_text())
    rows = [json.loads(line) for line in (folder / 'evaluations.jsonl').read_text().splitlines()]
    assert len(rows) == result['computed_true_evaluations'] == 1000
    with np.load(folder / 'best.npz') as arrays:
        best = {key: arrays[key].copy() for key in arrays.files}
    with np.load(folder / 'best_recall_analysis_only.npz') as arrays:
        recall = {key: arrays[key].copy() for key in arrays.files}
    max_row = rows[result['best_recall_evaluation'] - 1]
    np.testing.assert_allclose(max_row['peak_recall'], result['best_encountered_recall'])
    return dict(root=root, result=result, rows=rows, best=best, recall=recall, max_row=max_row)


def plot(runs, output):
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'savefig.facecolor': 'white'})
    pages = []
    with PdfPages(output / 'all_plots.pdf') as pdf:
        def save(fig, name, label):
            for extension in ('png', 'pdf'):
                fig.savefig(output / f'{name}.{extension}', dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
            pages.append((name, label))

        fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout='constrained')
        for col, run in enumerate(runs):
            rows, result = run['rows'], run['result']
            x = np.array([row['evaluation'] for row in rows])
            axes[0, col].scatter(x, [row['loss'] for row in rows], color=SELECTED, alpha=.12, s=7,
                label='Evaluated candidates', rasterized=True)
            axes[0, col].step(x, [row['best_objective'] for row in rows], where='post',
                color=SELECTED, lw=2, label='Selected incumbent')
            axes[0, col].set(yscale='log', ylabel='Peak-objective loss (lower is better)',
                title=f"{result['n_points']} electrons | {result['search_wall_seconds']/60:.1f} min")
            axes[1, col].step(x, [100 * row['incumbent_peak_recall'] for row in rows],
                where='post', color=SELECTED, lw=1.8, label='Selected incumbent')
            axes[1, col].step(x, 100 * np.maximum.accumulate([row['peak_recall'] for row in rows]),
                where='post', color=RECALL, ls='--', lw=1.8, label='Best encountered (analysis only)')
            axes[1, col].set(ylabel='Strict peak recall (%)', ylim=(0, 30))
            axes[2, col].scatter(x, [row['spectrum_mse'] for row in rows], color=SELECTED,
                alpha=.12, s=7, rasterized=True)
            axes[2, col].step(x, [row['incumbent_spectrum_mse'] for row in rows],
                where='post', color=SELECTED, lw=1.8)
            axes[2, col].set(ylabel='Full-spectrum MSE (analysis only)')
            for ax in axes[:, col]:
                ax.set(xlabel='Fresh full-spectrum evaluations', xlim=(1, 1000))
                ax.grid(alpha=.2)
            axes[0, col].legend(fontsize=8)
            axes[1, col].legend(fontsize=8)
        fig.suptitle('Bare-transition W1 | 16 FastMap dimensions | seed 43\n'
            'Only peak-objective loss drives optimization; strict recall tolerance = 0.02', fontsize=15)
        save(fig, 'convergence', 'Loss, peak recall and MSE versus evaluations')

        for run in runs:
            result, best, recall = run['result'], run['best'], run['recall']
            n = result['n_points']
            target_count = result['objective_metrics']['target_peak_count']
            selected_count = result['objective_metrics']['matched_peaks_within_tolerance']
            recall_count = run['max_row']['matched_peaks_within_tolerance']
            fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout='constrained', sharey=True)
            for row, (spectrum, color, label, metrics) in enumerate([
                    (best['spectrum'], SELECTED, f'Final selected: {selected_count}/{target_count} matches',
                        result['objective_metrics']),
                    (recall['spectrum'], RECALL, f'Best encountered recall: {recall_count}/{target_count} matches',
                        run['max_row'])]):
                for col, (lo, hi) in enumerate(((.1, 15), (15, 30))):
                    ax = axes[row, col]
                    f, target = best['frequencies'], best['target_spectrum']
                    mask = (f >= lo) & (f <= hi)
                    ax.plot(f[mask], target[mask], color=TARGET, lw=1.1, alpha=.8, label='Target')
                    ax.plot(f[mask], spectrum[mask], color=color, lw=.95, alpha=.85, label=label)
                    # Green circles identify candidate peaks assigned within the strict tolerance.
                    close = [metrics['candidate_peaks'][a['candidate']] for a in metrics['assignments']
                        if a['frequency_error'] <= .02]
                    close = [p for p in close if lo <= p['frequency'] <= hi]
                    ax.scatter([p['frequency'] for p in close], [p['height'] for p in close],
                        edgecolor='#009e73', facecolor='none', s=40, lw=1.3, zorder=5,
                        label='Strictly matched peak')
                    ax.set(xlabel='Frequency', ylabel='EELS intensity', xlim=(lo, hi))
                    ax.grid(alpha=.15)
                    ax.legend(fontsize=8, loc='upper right')
                loss = metrics['objective']
                axes[row, 0].set_title(f'{label} | peak loss {loss:.6f}', loc='left', fontsize=11)
            fig.suptitle(f'{n} electrons: target versus reconstructed spectra\n'
                'Top: optimizer selection. Bottom: retrospective recall diagnostic; not used for selection.', fontsize=14)
            save(fig, f'N{n}_spectra', f'{n} electrons: spectra and strictly matched peaks')

            fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout='constrained')
            items = [(best['target_positions'], TARGET, 'Target layout'),
                (best['positions'], SELECTED, f'Selected | {selected_count}/{target_count} peaks'),
                (recall['positions'], RECALL, f'Best recall | {recall_count}/{target_count} peaks')]
            for ax, (positions, color, title) in zip(axes, items):
                ax.scatter(positions[0], positions[1], s=55, c=color, edgecolor='white', linewidth=.6)
                ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025), aspect='equal', xlabel='x', ylabel='y', title=title)
                ax.set_xticks(np.arange(0, 1.01, .2))
                ax.set_yticks(np.arange(0, 1.01, .2))
                ax.grid(alpha=.2)
            fig.suptitle(f'{n} electrons | unit-square domain | grid spacing 0.05', fontsize=14)
            save(fig, f'N{n}_layouts', f'{n} electrons: target, selected and best-recall layouts')

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
        for run in runs:
            rows, result = run['rows'], run['result']
            n = result['n_points']
            axes[0].plot([r['elapsed_seconds']/60 for r in rows], [r['evaluation'] for r in rows],
                label=f'{n} electrons ({result["search_wall_seconds"]/60:.1f} min)')
            times = np.array([r['objective_seconds'] for r in rows])
            rolling = np.convolve(times, np.ones(25)/25, mode='valid')
            axes[1].plot(np.arange(25, len(rows)+1), rolling, label=f'{n} electrons')
        axes[0].set(xlabel='Search elapsed time (minutes)', ylabel='Completed evaluations',
            title='Measured throughput, including logging and search')
        axes[1].set(xlabel='Evaluation', ylabel='Forward + scoring time (seconds)',
            title='Mean of the most recent 25 evaluations')
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        fig.suptitle('Bare-transition W1, 16D: timing', fontsize=14)
        save(fig, 'timing', 'Evaluation throughput and objective timings')

    manifest = {}
    for run in runs:
        for filename in ('results.json', 'evaluations.jsonl', 'best.npz', 'best_recall_analysis_only.npz'):
            path = run['root'] / 'trial' / filename
            manifest[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / 'input_sha256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lines = ['# Bare-transition W1, 16D: 1,000-evaluation plots', '',
        '[All plots as one PDF](all_plots.pdf)', '',
        'Generated from saved logs and spectra; no forward calculations or optimization were rerun. '
        'Only peak loss selected the final candidates. Best-recall candidates are retrospective diagnostics.', '']
    for name, label in pages:
        lines.append(f'- {label}: [PNG]({name}.png) · [PDF]({name}.pdf)')
    (output / 'INDEX.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'output': str(output.resolve()), 'figures': len(pages), 'pdf_pages': len(pages)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=2, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot([load(root) for root in args.runs], args.output)


if __name__ == '__main__':
    main()
