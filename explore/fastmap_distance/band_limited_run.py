"""Run the selected FastMap setup on a freshly computed bounded frequency band."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from FastMapSolver.instrumentation import timing_events
from FastMapSolver.run_io import _provenance
from problems.plasmon.problem import PlasmonProblem
from .algorithm_sweep import now, write_json, sha256_file
from .descriptor_suite import source_snapshot
from .fixed_evaluation_run import FixedEvaluationTrial, report
from .long_algorithm_sweep import acquire_lock, verify_manifest


def run(plan_path, root, cpu):
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {cpu})
    verify_manifest(Path.cwd())
    lock = acquire_lock(root)
    plan = json.loads(plan_path.read_text())
    base = json.loads(Path(plan['base_config']).read_text())
    base['solver']['run']['seed'] = plan['seeds'][0]
    started = time.perf_counter()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'cases').mkdir()
    (root / 'validation').mkdir()
    state = {'status': 'running', 'started_utc': now(), 'cpu': cpu, 'pid': os.getpid(),
        'runtime_directory': str(Path.cwd()), 'selection': plan['selection']}
    write_json(root / 'run.json', state)
    write_json(root / 'plan.json', plan)
    write_json(root / 'base_config.json', base)
    write_json(root / 'provenance.json', _provenance())
    source_snapshot(root)
    problem = PlasmonProblem.from_config(base['problem'])
    positions = np.asarray(base['target_positions'], dtype=float)
    clock = time.perf_counter()
    target = problem.spectrum(positions)
    target_seconds = time.perf_counter() - clock
    problem.target_spectrum = tuple(target)
    case = root / 'cases' / f"N_{base['problem']['n_points']}.npz"
    np.savez_compressed(case, positions=positions, frequencies=problem.frequencies, spectrum=target)
    write_json(root / 'cases.json', {'frequency_range': [problem.frequencies[0], problem.frequencies[-1]],
        'target_forward_seconds': target_seconds, 'target_peak_count': len(problem._get_peak_objective().target_peaks),
        'positions': positions.tolist(), 'target_self_loss': problem.score_spectrum(target)['objective']})
    print(json.dumps({'event': 'target_ready', 'peak_count': len(problem._get_peak_objective().target_peaks),
        'frequency_count': len(problem.frequencies), 'frequency_max': max(problem.frequencies)}), flush=True)
    try:
        with timing_events(root / 'timing_events.jsonl'):
            trial = FixedEvaluationTrial(plan, base, case, base['problem']['n_points'],
                plan['dimensions'][0], plan['seeds'][0], root / 'trial', root, base['solver']['distance']['type'])
            result = trial.run()
        report(root / 'trial', result, trial.rows)
        # Correct the inherited summary title to the realized dimensionality.
        from .gradient_pilot_report import individual
        import matplotlib.pyplot as plt
        plotted = dict(result, wall_budget_seconds=result['search_wall_seconds'])
        figure = individual({'result': plotted, 'events': trial.rows, 'folder': root / 'trial',
            'method': 'fastmap', 'n': result['n_points'], 'seed': result['seed']}, x_key='evaluation')
        figure.suptitle(f"{result['n_points']} electrons | bare-transition W1 | {trial.dimensions}D | seed {trial.seed}\n"
            f"Frequency {problem.frequencies[0]:g}–{problem.frequencies[-1]:g}; "
            f"peak loss {result['best_objective']:.6f}; recall {result['objective_metrics']['peak_recall']:.1%}")
        for ext in ['png', 'pdf']:
            figure.savefig(root / 'trial' / f'summary.{ext}', dpi=160)
        plt.close(figure)
        if result['status'] != 'complete':
            raise RuntimeError(f"Trial ended with status {result['status']}")
        fine_config = dict(base['problem'])
        fine_config['frequency_resolution'] = plan['fine_frequency_count']
        fine_problem = PlasmonProblem.from_config(fine_config)
        clock = time.perf_counter()
        fine_target = fine_problem.spectrum(positions)
        fine_best = fine_problem.spectrum(trial.codec.decode(result['best_sites']))
        fine_problem.target_spectrum = tuple(fine_target)
        fine_metrics = fine_problem.score_spectrum(fine_best)
        fine_seconds = time.perf_counter() - clock
        np.savez_compressed(root / 'fine_check.npz', frequencies=fine_problem.frequencies,
            target_spectrum=fine_target, best_spectrum=fine_best)
        write_json(root / 'fine_check.json', {'frequency_count': len(fine_problem.frequencies),
            'frequency_range': [min(fine_problem.frequencies), max(fine_problem.frequencies)],
            'seconds': fine_seconds, 'metrics': fine_metrics, 'selection': 'analysis-only after optimization'})
        state.update(status='complete', evaluations=len(trial.rows), search_seconds=result['search_wall_seconds'],
            target_seconds=target_seconds, fine_check_seconds=fine_seconds,
            peak_loss=result['best_objective'], peak_recall=result['objective_metrics']['peak_recall'])
        m = result['objective_metrics']
        search = base['solver']['search']
        (root / 'REPORT.md').write_text(
            '# Band-limited FastMap run\n\n'
            f"{result['n_points']} electrons; bare-transition W1; {trial.dimensions} dimensions; "
            f"seed {trial.seed}; pool {base['solver']['pool_size']}; {search['num_starts']} starts; "
            f"{plan['round_evaluation_budget']} evaluations/round. "
            f"Completed {len(trial.rows):,} true evaluations in {result['search_wall_seconds']:.1f} seconds.\n\n"
            f"Optimization frequencies: {min(problem.frequencies):g}–{max(problem.frequencies):g}, "
            f"{len(problem.frequencies):,} points. Target geometry and physical parameters are unchanged. "
            'The peak objective uses only this band. Its scalar loss is not directly comparable with the broad-band runs.\n\n'
            f"Selected peak loss: {result['best_objective']:.8f}; matches: {m['matched_peaks_within_tolerance']}/"
            f"{m['target_peak_count']} ({m['peak_recall']:.1%}); analysis MSE: {m['spectrum_mse']:.8f}.\n\n"
            f"Independent {len(fine_problem.frequencies):,}-frequency check in the same band: peak loss {fine_metrics['objective']:.8f}; "
            f"recall {fine_metrics['peak_recall']:.1%}. It does not affect selection.\n\n"
            '[Run plot](trial/summary.png) · [PDF](trial/summary.pdf) · [Evaluation curves](trial/evaluation_curves.png) · '
            '[Exact settings](trial/config.json) · [All evaluations](trial/evaluations.csv) · [Fine check](fine_check.json)\n')
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        state.update(finished_utc=now(), wall_seconds=time.perf_counter() - started)
        write_json(root / 'run.json', state)
        lock.close()
    files = {str(p.relative_to(root)): sha256_file(p)
        for p in root.rglob('*') if p.is_file() and p.name != 'artifact_sha256.json'}
    write_json(root / 'artifact_sha256.json', files)
    print(json.dumps(state), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=0)
    args = parser.parse_args()
    run(args.plan.resolve(), args.output.resolve(), args.cpu)


if __name__ == '__main__':
    main()
