"""Fixed unique-evaluation budget using the audited dimension-study evaluator."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .algorithm_sweep import merged, now, write_json, sha256_file
from .dimension_optimization import DimensionTrial, prepare_cases
from .gradient_pilot import BudgetExpired


from experiment import FixedEvaluationTrial


def report(root, result, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .gradient_pilot_report import individual, write_csv

    write_csv(root / 'evaluations.csv', [{k: v for k, v in row.items()
        if not isinstance(v, (list, dict))} for row in rows])
    # The reused plotting helper extends curves to wall_budget_seconds.
    plotted = dict(result, wall_budget_seconds=result['search_wall_seconds'])
    run = {'result': plotted, 'events': rows, 'folder': root,
           'method': 'fastmap', 'n': result['n_points'], 'seed': result['seed']}
    figure = individual(run, x_key='evaluation')
    figure.suptitle(f"N={result['n_points']} | bare-transition W1 | {result['dimensions']} dimensions | seed {result['seed']}\n"
        f"{len(rows)} evaluations; peak loss {result['best_objective']:.6f}; "
        f"strict recall {result['objective_metrics']['peak_recall']:.1%}")
    for ext in ('png', 'pdf'):
        figure.savefig(root / f'summary.{ext}', dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(3, 1, figsize=(10, 10), layout='constrained')
    for ax, key, label in zip(axes,
            ('best_objective', 'incumbent_peak_recall', 'incumbent_spectrum_mse'),
            ('Peak loss', 'Strict peak recall', 'MSE: analysis only')):
        ax.step([r['evaluation'] for r in rows], [r[key] for r in rows], where='post')
        ax.set(xlabel='Fresh full-spectrum evaluations', ylabel=label)
        ax.grid(alpha=.2)
    for ext in ('png', 'pdf'):
        figure.savefig(root / f'evaluation_curves.{ext}', dpi=150)
    plt.close(figure)
    m = result['objective_metrics']
    config = json.loads((root / 'config.json').read_text())
    search = config['solver']['search']
    dimensions = config['solver']['embedding']['dimensions']
    frequencies = np.asarray(config['problem'].get('frequencies',
        np.linspace(*config['problem'].get('frequency_range', [.1, 30.]),
            config['problem'].get('frequency_resolution', 6001))))
    (root / 'REPORT.md').write_text(
        f"# Bare transitions, {dimensions} dimensions, {result['n_points']} electrons\n\n"
        f"Status: {result['status']}. Seed: {result['seed']}. Fresh evaluations: {len(rows)}.\n\n"
        f"Pool: {config['solver']['pool_size']}; starts: {search['num_starts']}; "
        f"round evaluation budget: {search['round_evaluation_budget']}; "
        f"terminal elite fraction: {search['elite_count']}.\n\n"
        f"Peak loss: {result['best_objective']:.8f}; strict recall: {m['peak_recall']:.2%}; "
        f"analysis MSE: {m['spectrum_mse']:.8f}.\n\n"
        f"Search: {result['search_wall_seconds']/60:.2f} minutes. Independent verification: "
        f"{result.get('verification_seconds', 0):.3f} seconds.\n\n"
        f"Best encountered recall (retrospective only): {result['best_encountered_recall']:.2%}, "
        f"evaluation {result['best_recall_evaluation']}.\n\n"
        "Only true peak loss drives selection. Cached queries do not consume the unique-evaluation budget. "
        "Target generation and independent verification are outside the search count. "
        f"Frequency range: {frequencies[0]:g}–{frequencies[-1]:g}; {len(frequencies):,} samples; "
        f"gamma={config['problem']['physical']['gamma']}. The paired backend and mixed grid proposals are used.\n\n"
        "[Summary](summary.png) · [Evaluation curves](evaluation_curves.png) · "
        "[Exact settings](config.json) · [Timing/results](results.json) · [Evaluation CSV](evaluations.csv)\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--cpu', type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if type(plan['evaluation_budget']) is not int or plan['evaluation_budget'] < 1:
        raise ValueError('evaluation_budget must be a positive integer')
    os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    from .descriptor_suite import source_snapshot
    from FastMapSolver.run_io import _provenance
    base = json.loads(Path(plan['base_config']).read_text())
    base = merged(base, {'solver': plan.get('solver_overrides', {})})
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'plan.json', plan)
    write_json(root / 'base_config.json', base)
    write_json(root / 'provenance.json', _provenance())
    source_snapshot(root)
    cases = prepare_cases(dict(plan, counts=[args.n]), base, root, args.reference_root)
    from FastMapSolver.instrumentation import timing_events
    context = timing_events(root / 'timing_events.jsonl') if plan.get('record_computation_events', False) else nullcontext()
    with context:
        trial = FixedEvaluationTrial(plan, base, Path(cases[str(args.n)]['path']), args.n,
            plan['dimensions'][0], plan['seeds'][0], root / 'trial', root, 'bare_transitions')
        result = trial.run()
    report(root / 'trial', result, trial.rows)
    files = {str(p.relative_to(root)): sha256_file(p)
        for p in root.rglob('*') if p.is_file() and p.name != 'artifact_sha256.json'}
    write_json(root / 'artifact_sha256.json', files)
    print(json.dumps({'status': result['status'], 'evaluations': len(trial.rows),
        'peak_loss': result['best_objective'], 'recall': result['objective_metrics']['peak_recall'],
        'search_seconds': result['search_wall_seconds']}), flush=True)
    if result['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
