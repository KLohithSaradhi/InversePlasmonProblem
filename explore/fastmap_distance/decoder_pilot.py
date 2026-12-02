"""Run the small paired fixed-evaluation FMED decoder pilot on frozen code."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from .algorithm_sweep import now, physical_cores, write_json
from .long_algorithm_sweep import acquire_lock, verify_manifest


def read_heartbeat(path):
    """A worker may atomically replace its progress file during this read."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def suite(plan_path, root, reference_root):
    from .descriptor_suite import source_snapshot
    from FastMapSolver.run_io import _provenance
    plan = json.loads(plan_path.read_text())
    verify_manifest(Path.cwd())
    lock = acquire_lock(root)
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('configs', 'trials', 'logs', 'validation'):
        (root / folder).mkdir()
    write_json(root / 'config.json', plan)
    write_json(root / 'provenance.json', _provenance())
    source_snapshot(root)
    cpus, siblings = physical_cores(len(plan['seeds']))
    if len(cpus) != len(plan['seeds']):
        raise RuntimeError('Need one physical core per paired seed')
    coordinator = set(os.sched_getaffinity(0)) - set(siblings)
    if coordinator:
        os.sched_setaffinity(0, coordinator)
    jobs = []
    for seed, cpu in zip(plan['seeds'], cpus):
        block = [(n, arm) for n in plan['counts'] for arm in plan['arms']]
        random.Random(plan['screening_run_seed'] + seed).shuffle(block)
        for n, arm in block:
            trial_plan = deepcopy(plan)
            trial_plan.update(counts=[n], seeds=[seed])
            if arm in ('embedding_decoder', 'projected_decoder'):
                trial_plan['solver_overrides']['mutation'] = deepcopy(plan['decoder'])
                trial_plan['solver_overrides']['mutation']['objective'] = (
                    'projection' if arm == 'projected_decoder' else 'anchor_distances')
            name = f'N{n}_{arm}_seed{seed}'
            config = root / 'configs' / f'{name}.json'
            write_json(config, trial_plan)
            jobs.append({'name': name, 'n_points': n, 'arm': arm, 'seed': seed, 'cpu': cpu,
                'config': str(config.resolve()), 'output': str((root / 'trials' / name).resolve()),
                'status': 'pending'})
    started = time.perf_counter()
    state = {'status': 'running', 'started_utc': now(), 'pid': os.getpid(),
        'worker_cpus': cpus, 'reserved_siblings': siblings, 'jobs': jobs}
    pending, active = list(jobs), {}

    def save():
        state['elapsed_seconds'] = time.perf_counter() - started
        write_json(root / 'suite.json', state)
        live = []
        for cpu, (process, job, stream, clock) in active.items():
            path = Path(job['output']) / 'trial/heartbeat.json'
            heartbeat = read_heartbeat(path)
            live.append({'name': job['name'], 'process_seconds': time.perf_counter() - clock, **heartbeat})
        write_json(root / 'heartbeat.json', {'utc': now(), 'status': state['status'],
            'completed': sum(j['status'] == 'complete' for j in jobs),
            'failed': sum(j['status'] == 'failed' for j in jobs), 'pending': len(pending), 'active': live})

    try:
        while pending or active:
            if (root / 'STOP').exists():
                raise KeyboardInterrupt('Decoder pilot STOP requested')
            for cpu in cpus:
                if cpu in active:
                    continue
                job = next((j for j in pending if j['cpu'] == cpu), None)
                if job is None:
                    continue
                pending.remove(job)
                stream = (root / 'logs' / f"{job['name']}.log").open('x')
                command = [sys.executable, '-u', '-m', 'explore.fastmap_distance.fixed_evaluation_run',
                    '--plan', job['config'], '--output', job['output'],
                    '--reference-root', str(reference_root), '--n', str(job['n_points']), '--cpu', str(cpu)]
                env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                    'OPENBLAS_NUM_THREADS': '1', 'MPLCONFIGDIR': '/tmp/eels-decoder-pilot-mpl'}
                clock = time.perf_counter()
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
                job.update(status='running', pid=process.pid, started_utc=now(), command=command)
                active[cpu] = process, job, stream, clock
                print(json.dumps({'event': 'started', 'name': job['name'], 'utc': now()}), flush=True)
            for cpu, (process, job, stream, clock) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                stream.close()
                job.update(status='complete' if code == 0 else 'failed', returncode=code,
                    finished_utc=now(), process_seconds=time.perf_counter() - clock)
                del active[cpu]
                print(json.dumps({'event': 'finished', 'name': job['name'], 'status': job['status'], 'utc': now()}), flush=True)
            save()
            time.sleep(.5)
        state['status'] = 'complete' if all(j['status'] == 'complete' for j in jobs) else 'complete_with_failures'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        for process, job, stream, clock in active.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            stream.close()
            job.update(status='interrupted', returncode=process.returncode)
        active.clear()
        raise
    finally:
        state['finished_utc'] = now()
        save()
        from .decoder_pilot_report import report
        report(root)
        lock.close()
    if state['status'] != 'complete':
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference-root', required=True, type=Path)
    args = parser.parse_args()
    suite(args.plan.resolve(), args.output.resolve(), args.reference_root.resolve())


if __name__ == '__main__':
    main()
