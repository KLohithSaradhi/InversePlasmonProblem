"""Saved-data reports and audits for the FMED mutation pilot."""
import json
from pathlib import Path
import statistics
import hashlib
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .algorithm_sweep import write_json
from .gradient_pilot_report import individual, write_csv

LABELS = {'mixed': 'Current mixed mutation', 'embedding_decoder': 'Paper FMED decoder',
    'projected_decoder': 'Direct projection decoder'}
COLORS = {'mixed': '#0072b2', 'embedding_decoder': '#d55e00', 'projected_decoder': '#009e73'}


def report(root):
    state = json.loads((root / 'suite.json').read_text())
    plan = json.loads((root / 'config.json').read_text())
    plots = root / 'plots'
    plots.mkdir(exist_ok=True)
    rows, runs, decode = [], [], []
    audit = {'paired_initial_pools': 0, 'true_evaluations': 0, 'stored_spectra': 0,
        'endpoint_distance_checks': 0, 'verified_trials': 0}
    for job in state['jobs']:
        folder = Path(job['output']) / 'trial'
        if not (folder / 'results.json').exists():
            continue
        result = json.loads((folder / 'results.json').read_text())
        if not result.get('objective_metrics'):
            continue
        events = [json.loads(line) for line in (folder / 'evaluations.jsonl').read_text().splitlines()]
        metrics = result['objective_metrics']
        decoder = result['algorithm_diagnostics'].get('embedding_decoder', {})
        item = {'name': job['name'], 'n_points': job['n_points'], 'arm': job['arm'], 'seed': job['seed'],
            'status': result['status'], 'peak_loss': result['best_objective'],
            'strict_recall': metrics['peak_recall'], 'strict_matches': metrics['matched_peaks_within_tolerance'],
            'target_peaks': metrics['target_peak_count'], 'analysis_MSE': metrics['spectrum_mse'],
            'best_encountered_recall': result['best_encountered_recall'],
            'evaluations': len(events), 'search_seconds': result['search_wall_seconds'],
            'objective_seconds': result['objective_seconds'], 'decoder_seconds': decoder.get('seconds', 0),
            'decoder_queries': decoder.get('queries', 0), 'decoder_accepted': decoder.get('accepted', 0)}
        rows.append(item)
        runs.append({'job': job, 'folder': folder, 'result': result, 'events': events,
            'n': job['n_points'], 'seed': job['seed'], 'method': 'fastmap'})
        for record in decoder.get('records', []):
            decode.append({'name': job['name'], 'arm': job['arm'], 'n_points': job['n_points'], 'seed': job['seed'], **record})
        if job['status'] == 'complete':
            assert len(events) == result['computed_true_evaluations'] == result['budgeted_evaluations'] == plan['evaluation_budget']
            assert all(r['within_budget'] for r in events)
            assert result['verified_peak_loss'] == result['best_objective'] == min(r['loss'] for r in events)
            assert all(v == 8 for h in result['algorithm_diagnostics']['round_history'] for v in h['start_quotas'])
            with sqlite3.connect(folder / 'evaluations.sqlite3') as connection:
                count = connection.execute('SELECT count(*) FROM evaluations').fetchone()[0]
            assert count == len(events)
            audit['true_evaluations'] += len(events)
            audit['stored_spectra'] += count
            audit['verified_trials'] += 1
    write_csv(root / 'run_summary.csv', rows)
    write_json(root / 'decoder_queries.json', decode)
    scalar_decode = [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in decode]
    write_csv(root / 'decoder_queries.csv', scalar_decode)
    accepted = [r for r in decode if r['status'] == 'accepted']
    for r in accepted:
        np.testing.assert_allclose(r['exact_loss'], r['repaired_loss'], rtol=1e-8, atol=1e-10)
        assert len(r['sites']) == len(set(r['sites'])) == r['n_points']
        assert 0 <= min(r['sites']) and max(r['sites']) < 441
        assert r['continuous_loss'] <= r['initial_loss'] + 1e-12
    audit['endpoint_distance_checks'] = len(accepted)
    pairs, aggregate = [], []
    lookup = {(r['n_points'], r['seed'], r['arm']): r for r in rows if r['status'] == 'complete'}
    for n in plan['counts']:
        for seed in plan['seeds']:
            left = lookup.get((n, seed, 'mixed'))
            if left is None:
                continue
            for experimental in plan['arms'][1:]:
                right = lookup.get((n, seed, experimental))
                if right is None:
                    continue
                parents = []
                for arm in ['mixed', experimental]:
                    folder = root / 'trials' / f'N{n}_{arm}_seed{seed}' / 'trial'
                    parents.append(json.loads((folder / 'initial_pool.json').read_text())['sites'])
                assert parents[0] == parents[1]
                # Before mutation, starts/queries/scores must be identical.
                matched_runs = [next(r for r in runs if r['job']['name'] == f'N{n}_{arm}_seed{seed}')
                    for arm in ['mixed', experimental]]
                initial = [[(e['sites'], e['loss']) for e in r['events']
                    if r['result']['algorithm_diagnostics']['evaluation_history'][e['evaluation']-1]['round'] == 1]
                    for r in matched_runs]
                assert initial[0] == initial[1]
                audit['paired_initial_pools'] += 1
                pairs.append({'n_points': n, 'seed': seed, 'arm': experimental,
                    **{key + '_difference': right[key] - left[key]
                       for key in ['peak_loss', 'strict_recall', 'best_encountered_recall', 'analysis_MSE', 'search_seconds']}})
        for arm in plan['arms']:
            values = [r for r in rows if r['n_points'] == n and r['arm'] == arm and r['status'] == 'complete']
            if values:
                aggregate.append({'n_points': n, 'arm': arm, 'complete': len(values),
                    **{'mean_' + k: statistics.mean(v[k] for v in values) for k in
                       ['peak_loss', 'strict_recall', 'best_encountered_recall', 'analysis_MSE',
                        'search_seconds', 'decoder_seconds', 'decoder_queries', 'decoder_accepted']}})
    write_csv(root / 'paired_comparisons.csv', pairs)
    write_csv(root / 'aggregate.csv', aggregate)
    write_json(root / 'validation/artifact_audit.json', audit)

    with PdfPages(plots / 'all_runs.pdf') as pdf:
        for run in runs:
            plotted = {**run, 'result': {**run['result'], 'wall_budget_seconds': run['result']['search_wall_seconds']}}
            fig = individual(plotted)
            r = run['result']
            fig.suptitle(f"N={run['n']} | {LABELS[run['job']['arm']]} | seed {run['seed']}\n"
                f"Peak loss {r['best_objective']:.6f}; recall {r['objective_metrics']['peak_recall']:.1%}")
            fig.savefig(run['folder'] / 'pilot_summary.png', dpi=140)
            pdf.savefig(fig)
            plt.close(fig)
    fig, axes = plt.subplots(len(plan['counts']), 3, figsize=(14, 8), squeeze=False, layout='constrained')
    for row, n in enumerate(plan['counts']):
        for col, (key, label) in enumerate([('peak_loss', 'Peak loss (lower better)'),
                ('strict_recall', 'Selected strict recall'), ('best_encountered_recall', 'Best encountered recall: diagnostic')]):
            ax = axes[row, col]
            for seed in plan['seeds']:
                values = [lookup.get((n, seed, arm)) for arm in plan['arms']]
                if all(values):
                    ax.plot(range(len(plan['arms'])), [v[key] for v in values], marker='o', alpha=.65, label=f'Seed {seed}')
            ax.set(xticks=range(len(plan['arms'])), xticklabels=['Mixed', 'Paper', 'Projection'], ylabel=label, title=f'N={n}')
            ax.grid(alpha=.2)
            if row == 0 and col == 0:
                ax.legend()
    fig.suptitle(f"FMED mutation pilot | {plan['evaluation_budget']} true evaluations per trial | 16 dimensions")
    for ext in ['png', 'pdf']:
        fig.savefig(plots / f'paired_results.{ext}', dpi=160)
    plt.close(fig)
    if accepted:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
        groups = [(10, 'anchor_distances', '#0072b2'), (20, 'anchor_distances', '#d55e00'),
            (10, 'projection', '#009e73'), (20, 'projection', '#cc79a7')]
        for n, mode, color in groups:
            a = [r for r in accepted if r['n_points'] == n and r['objective_mode'] == mode]
            if not a:
                continue
            initial = np.array([r['initial_loss'] for r in a])
            continuous = np.array([r['continuous_loss'] for r in a])
            grid = np.array([r['repaired_loss'] for r in a])
            label = f'N={n}, {mode}'
            axes[0, 0].scatter(initial, continuous, s=12, alpha=.4, c=color, label=label)
            axes[0, 1].scatter(initial, grid, s=12, alpha=.4, c=color, label=label)
            axes[1, 0].scatter([r['seed_latent_error'] for r in a], [r['latent_error'] for r in a],
                s=12, alpha=.4, c=color, label=label)
            durations = np.sort([r['seconds'] for r in a])
            axes[1, 1].plot(durations, np.arange(1, len(a)+1)/len(a), c=color, label=label)
        for ax, xlabel, ylabel in [(axes[0, 0], 'Initial decoder loss', 'Continuous decoder loss'),
                (axes[0, 1], 'Initial decoder loss', 'Repaired grid decoder loss'),
                (axes[1, 0], 'Seed to requested point', 'Child to requested point')]:
            limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.plot([0, limit], [0, limit], '--', c='gray', lw=.8)
            ax.set(xlabel=xlabel, ylabel=ylabel)
        axes[1, 1].set(xlabel='Seconds per accepted decoding query', ylabel='Empirical cumulative fraction')
        for ax in axes.flat:
            ax.legend()
            ax.grid(alpha=.2)
        fig.suptitle('Decoder fidelity and cost | below diagonal indicates improvement')
        for ext in ['png', 'pdf']:
            fig.savefig(plots / f'decoding_diagnostics.{ext}', dpi=160)
        plt.close(fig)
    lines = ['# FastMap gradient-decoder pilot', '', f"Status: **{state['status']}**; suite wall time {state['elapsed_seconds']/60:.2f} minutes.", '',
        'The experimental arm proposes mixtures of embedded terminal elites with small noise on active coordinates. '
        'The paper arm matches exact uniform bare-transition W1 distances against the nearest ten references. '
        'The projection arm differentiates through the fitted FastMap out-of-sample projection and minimizes actual coordinate error. '
        'Both use '
        'bounded position gradients, unique grid assignment and short gradient-ranked legal repair. '
        '80% of child slots are attempted through decoding; remaining slots are uniform restarts. '
        'Failed decoding slots use the original mixed sampler. Every endpoint distance is checked against the production metric.', '',
        'All arms use pool 64, eight starts, 64 evaluations per round, 16 requested FastMap dimensions and the same initial pool/first-round queries. '
        'Each of three seeds runs serially on its dedicated physical core, with randomized arm/count order. '
        'Only true peak loss selects incumbents; MSE and strict recall remain analysis-only. '
        'The primary budget is 128 unique full evaluations; search time includes all decoding, logging and repair overhead. '
        'Target checks and independent final verification are outside this count. A 900-second safety cap applies per trial.', '',
        '| N | Arm | Trials | Mean selected recall | Mean peak loss | Mean best encountered recall | Mean search seconds | Mean decoding seconds |',
        '|---|---|---|---|---|---|---|---|']
    for r in aggregate:
        lines.append(f"|{r['n_points']}|{r['arm']}|{r['complete']}|{r['mean_strict_recall']:.1%}|{r['mean_peak_loss']:.6f}|{r['mean_best_encountered_recall']:.1%}|{r['mean_search_seconds']:.1f}|{r['mean_decoder_seconds']:.2f}|")
    lines += ['', f"Decoder queries: {len(decode)}; accepted unique children: {len(accepted)}. "
        f"Continuous loss improved on {sum(r.get('continuous_loss', float('inf')) < r.get('initial_loss', 0) for r in decode)} queries. "
        f"Repaired grid loss improved over the initialization on {sum(r['repaired_loss'] < r['initial_loss'] for r in accepted)} accepted children. "
        f"Actual frozen-map coordinate error improved on {sum(r['latent_error'] < r['seed_latent_error'] for r in accepted)} accepted children.", '',
        'Distance reconstruction and peak accuracy are different measurements. A successful continuous decode may degrade after grid assignment; '
        'the FMED anchor-distance objective can also improve while projected-coordinate error worsens. '
        'Three seeds and one target per size provide exploratory evidence, not a general ranking. '
        'The 8D/16D calibration is spectrum-free and does not establish an optimization winner.', '',
        '[Paired results](plots/paired_results.png) · [Decoder diagnostics](plots/decoding_diagnostics.png) · '
        '[All trial plots](plots/all_runs.pdf) · [Run CSV](run_summary.csv) · [Paired differences](paired_comparisons.csv) · '
        '[Decoder query CSV](decoder_queries.csv) · [Full decoder traces](decoder_queries.json) · '
        '[Audit](validation/artifact_audit.json)', '']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    if state['status'] == 'complete':
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and p.name != 'artifact_sha256.json'}
        write_json(root / 'artifact_sha256.json', files)
    print(json.dumps({'report': str(root / 'REPORT.md'), 'audit': audit}), flush=True)
