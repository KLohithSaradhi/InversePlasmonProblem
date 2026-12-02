"""Retain completed decoder trials and retry unfinished ones on frozen workers."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .algorithm_sweep import now, write_json
from .decoder_pilot import read_heartbeat
from .long_algorithm_sweep import acquire_lock, verify_manifest


def archive_unfinished(root, jobs):
    """Move partial attempts aside; leave every completed output untouched."""
    attempts = root / 'attempts'
    attempts.mkdir(exist_ok=True)
    for job in jobs:
        if job['status'] == 'complete':
            continue
        output = Path(job['output'])
        log = root / 'logs' / f"{job['name']}.log"
        if output.exists() or log.exists():
            number = len(list(attempts.glob(job['name'] + '_*'))) + 1
            folder = attempts / f"{job['name']}_{number:03d}"
            folder.mkdir()
            write_json(folder / 'job.json', job)
            if output.exists():
                shutil.move(str(output), str(folder / 'output'))
            if log.exists():
                shutil.move(str(log), str(folder / 'worker.log'))
        job['status'] = 'pending'


def resume(root, reference_root):
    lock = acquire_lock(root)
    runtime = root.parent / (root.name + '_runtime')
    verify_manifest(runtime)
    plan = json.loads((root / 'config.json').read_text())
    state = json.loads((root / 'suite.json').read_text())
    jobs = state['jobs']
    if state['status'] == 'complete':
        raise ValueError('Pilot is already complete')
    for job in jobs:
        if job['status'] == 'complete':
            result = json.loads((Path(job['output']) / 'trial/results.json').read_text())
            if result['status'] != 'complete' or result['computed_true_evaluations'] != plan['evaluation_budget']:
                raise ValueError('Completed job failed recovery validation')
    state.setdefault('resumptions', []).append({'utc': now(), 'previous_status': state['status'],
        'previous_error': state.get('error'), 'retained_complete': sum(j['status'] == 'complete' for j in jobs),
        'worker_runtime': str(runtime), 'coordinator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    archive_unfinished(root, jobs)
    shutil.copy2(__file__, root / 'validation/resume_decoder_pilot.py')
    shutil.copy2(Path(__file__).with_name('decoder_pilot.py'), root / 'validation/coordinator_monitor.py')
    cpus = state['worker_cpus']
    coordinator = set(os.sched_getaffinity(0)) - set(state['reserved_siblings'])
    if coordinator:
        os.sched_setaffinity(0, coordinator)
    state.update(status='running', pid=os.getpid())
    state.pop('error', None)
    state.pop('finished_utc', None)
    pending, active = [j for j in jobs if j['status'] != 'complete'], {}
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(state['started_utc'])).total_seconds()
    started = time.perf_counter() - elapsed

    def save():
        state['elapsed_seconds'] = time.perf_counter() - started
        write_json(root / 'suite.json', state)
        live = []
        for process, job, stream, clock in active.values():
            live.append({'name': job['name'], 'process_seconds': time.perf_counter() - clock,
                **read_heartbeat(Path(job['output']) / 'trial/heartbeat.json')})
        write_json(root / 'heartbeat.json', {'utc': now(), 'status': state['status'],
            'completed': sum(j['status'] == 'complete' for j in jobs),
            'failed': sum(j['status'] == 'failed' for j in jobs), 'pending': len(pending), 'active': live})

    try:
        while pending or active:
            if (root / 'STOP').exists():
                raise KeyboardInterrupt('STOP requested')
            for cpu in cpus:
                if cpu in active:
                    continue
                job = next((j for j in pending if j['cpu'] == cpu), None)
                if job is None:
                    continue
                pending.remove(job)
                stream = (root / 'logs' / f"{job['name']}.log").open('x')
                command = [sys.executable, '-u', '-m', 'explore.fastmap_distance.fixed_evaluation_run',
                    '--plan', job['config'], '--output', job['output'], '--reference-root', str(reference_root),
                    '--n', str(job['n_points']), '--cpu', str(cpu)]
                env = {**os.environ, 'PYTHONPATH': str(runtime), 'PYTHONDONTWRITEBYTECODE': '1',
                    'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                    'MPLCONFIGDIR': '/tmp/eels-decoder-pilot-mpl'}
                process = subprocess.Popen(command, cwd=runtime, env=env, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True)
                clock = time.perf_counter()
                job.update(status='running', pid=process.pid, started_utc=now(), command=command)
                active[cpu] = process, job, stream, clock
                print(json.dumps({'event': 'restarted', 'name': job['name'], 'utc': now()}), flush=True)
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
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    args = parser.parse_args()
    resume(args.output.resolve(), args.reference_root.resolve())


if __name__ == '__main__':
    main()
