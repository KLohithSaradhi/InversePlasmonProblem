"""Repeat a band-limited configuration across seeds in a frozen runtime."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .algorithm_sweep import now, physical_cores, write_json
from .long_algorithm_sweep import acquire_lock, verify_manifest


def read_optional(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def comparison(root, jobs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .gradient_pilot_report import write_csv
    cfg = json.loads((Path(jobs[0]['output']) / 'trial/config.json').read_text())
    solver = cfg['solver']
    search = solver['search']
    low, high = cfg['problem']['frequency_range']
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), layout='constrained')
    summary = []
    for job in jobs:
        folder = Path(job['output'])
        rows = [json.loads(line) for line in (folder / 'trial/evaluations.jsonl').read_text().splitlines()]
        # Bulk diagnostics can exceed a gigabyte for large pools. The durable
        # evaluation log and small run record contain all plotted scalars.
        state = json.loads((folder / 'run.json').read_text())
        selected = min((row for row in rows if row['within_budget']), key=lambda row: row['loss'])
        if selected['loss'] != state['peak_loss']:
            raise ValueError('Saved selection disagrees with the evaluation log')
        result = dict(best_objective=selected['loss'], search_wall_seconds=state['search_seconds'])
        metrics = selected
        fine = json.loads((folder / 'fine_check.json').read_text())
        summary.append(dict(seed=job['seed'], evaluations=len(rows), peak_loss=result['best_objective'],
            peak_recall=metrics['peak_recall'], matched_peaks=metrics['matched_peaks_within_tolerance'],
            target_peaks=metrics['target_peak_count'], analysis_mse=metrics['spectrum_mse'],
            search_seconds=result['search_wall_seconds'], fine_peak_loss=fine['metrics']['objective'],
            fine_peak_recall=fine['metrics']['peak_recall']))
        for ax, key, label in zip(axes,
                ('best_objective', 'incumbent_peak_recall', 'incumbent_spectrum_mse'),
                ('Peak loss', 'Strict peak recall', 'MSE (analysis only)')):
            ax.step([r['evaluation'] for r in rows], [r[key] for r in rows], where='post', label=f"Seed {job['seed']}")
            ax.set(xlabel='Objective evaluations', ylabel=label, xlim=(1, len(rows)))
            ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle(f"Pool {solver['pool_size']:,} · {search['num_starts']} starts · "
        f"{search['round_evaluation_budget']} evaluations per round · {low:g}–{high:g} frequency band")
    for ext in ('png', 'pdf'):
        fig.savefig(root / f'comparison.{ext}', dpi=160)
    plt.close(fig)
    write_json(root / 'summary.json', summary)
    write_csv(root / 'summary.csv', summary)
    lines = [f"# FastMap: pool {solver['pool_size']:,}, {len(jobs)} seeds", '',
        f"Bare-transition W1, {solver['embedding']['dimensions']} dimensions, "
        f"{cfg['problem']['n_points']} electrons, pool {solver['pool_size']:,}, "
        f"{search['num_starts']} starts, {search['round_evaluation_budget']} evaluations per round. "
        f"Each seed receives {summary[0]['evaluations']:,} unique evaluations in the {low:g}–{high:g} band. "
        'Only peak loss selects incumbents; MSE and strict recall are analysis-only. '
        'Target generation and final independent verification are outside the search count.', '',
        '| Seed | Evaluations | Peak loss | Matched peaks | MSE (analysis) |',
        '| --- | --- | --- | --- | --- |']
    for row in summary:
        lines.append(f"| {row['seed']} | {row['evaluations']} | {row['peak_loss']:.6f} | "
            f"{row['matched_peaks']}/{row['target_peaks']} | {row['analysis_mse']:.6f} |")
    lines += ['', '[Comparison vs evaluations](comparison.png) · [PDF](comparison.pdf) · '
        '[Summary and timings](summary.csv) · [Plan](plan.json)', '']
    for job in jobs:
        lines.append(f"- [Seed {job['seed']} plots, exact settings and logs](seed_{job['seed']}/REPORT.md)")
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(plan_path, root):
    verify_manifest(Path.cwd())
    lock = acquire_lock(root)
    plan = json.loads(plan_path.read_text())
    seeds = plan['seeds']
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Seeds must be nonempty and unique')
    cpus, reserved = physical_cores(len(seeds))
    if len(cpus) != len(seeds):
        raise ValueError('Not enough physical cores for simultaneous seeds')
    root.mkdir(parents=True, exist_ok=False)
    (root / 'configs').mkdir()
    (root / 'logs').mkdir()
    write_json(root / 'plan.json', plan)
    state = dict(status='running', started_utc=now(), pid=os.getpid(), runtime=str(Path.cwd()), jobs=[])
    started = time.perf_counter()
    processes = []
    try:
        for seed, cpu in zip(seeds, cpus):
            single = dict(plan, seeds=[seed])
            path = root / 'configs' / f'seed_{seed}.json'
            write_json(path, single)
            output = root / f'seed_{seed}'
            command = [sys.executable, '-m', 'explore.fastmap_distance.band_limited_run',
                '--plan', str(path), '--output', str(output), '--cpu', str(cpu)]
            log = (root / 'logs' / f'seed_{seed}.log').open('w')
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job = dict(seed=seed, cpu=cpu, output=str(output), pid=process.pid, command=command)
            state['jobs'].append(job)
            processes.append((process, log, job))
        write_json(root / 'suite.json', state)
        while any(process.poll() is None for process, _, _ in processes):
            if (root / 'STOP').exists():
                raise KeyboardInterrupt('STOP requested')
            progress = []
            for process, _, job in processes:
                heartbeat = read_optional(Path(job['output']) / 'trial/heartbeat.json')
                progress.append(dict(seed=job['seed'], returncode=process.poll(), **heartbeat))
            write_json(root / 'heartbeat.json', dict(utc=now(), jobs=progress))
            print(json.dumps(progress), flush=True)
            time.sleep(15)
        for process, _, job in processes:
            job['returncode'] = process.returncode
        if any(job['returncode'] != 0 for job in state['jobs']):
            raise RuntimeError('A worker failed; inspect logs; completed runs retained')
        comparison(root, state['jobs'])
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        for process, _, _ in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process, _, _ in processes:
            process.wait()
        raise
    finally:
        for _, log, _ in processes:
            log.close()
        state.update(finished_utc=now(), wall_seconds=time.perf_counter() - started)
        write_json(root / 'suite.json', state)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.output.resolve())
