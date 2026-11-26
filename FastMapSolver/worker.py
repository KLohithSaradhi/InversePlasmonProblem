"""Run a saved config, then independently verify its final spectrum on a finer grid."""
import argparse
import json
import threading
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

def main():
    from FastMapSolver.run_io import execute_run, _write_json
    from .checkpoint import ForwardCheckpoint, checkpoint_forward_calls, recovery_fingerprint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--recover-from', type=Path, help='Prior worker output containing checkpoint.sqlite3')
    args = parser.parse_args()
    config_path, output_path = args.config.resolve(), args.output_dir.resolve()
    if output_path.exists():
        raise FileExistsError(f'Choose a new output directory: {output_path}')
    config = json.loads(config_path.read_text())
    recover_file = args.recover_from.resolve()/'checkpoint.sqlite3' if args.recover_from else None
    if recover_file is not None and not recover_file.is_file():
        raise FileNotFoundError(f'No forward checkpoint: {recover_file}')
    cache = ForwardCheckpoint(output_path/'checkpoint.sqlite3', recovery_fingerprint(config), recover_file)
    stop = threading.Event()
    phase = {'value': 'optimization'}

    def heartbeat():
        while not stop.is_set():
            if output_path.exists():
                job_file = output_path/'job.json'
                if not job_file.exists():
                    _write_json(job_file, {'pid': os.getpid(), 'process_group': os.getpgrp(),
                        'status': 'running', 'command': sys.argv, 'config_source': str(config_path),
                        'output_directory': str(output_path),
                        'started_utc': datetime.now(timezone.utc).isoformat(),
                        'recover_from': str(args.recover_from) if args.recover_from else None})
                _write_json(output_path/'heartbeat.json', {
                    'utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                    'phase': phase['value'], 'cache': dict(cache.stats)})
            stop.wait(10)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    output = None
    try:
        with checkpoint_forward_calls(cache):
            output = execute_run(config_path, output_dir=output_path)
        phase['value'] = 'fine_grid_verification'
        import numpy as np
        import torch
        from scipy.signal import find_peaks
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from problems.plasmon.problem import PlasmonProblem

        def log(message):
            print(message, flush=True)
            with (output / 'run.log').open('a') as stream:
                stream.write(message+'\n')

        log('POST-VALIDATION: recomputing target and final solution at 48,001 frequencies.')
        started = time.perf_counter()
        result = json.loads((output / 'results.json').read_text())
        config = dict(result['problem'])
        config.pop('target_spectrum', None)
        frequencies = np.linspace(0.1, 30.0, 48001)
        config['frequencies'] = frequencies.tolist()
        fine_problem = PlasmonProblem.from_config(config)
        torch.set_num_threads(1)
        target = fine_problem.spectrum(result['target_positions'])
        best = fine_problem.spectrum(result['best_positions'])
        fine_rmse = float(np.sqrt(np.mean((target-best)**2)))
        separation = int(np.ceil(0.05/(frequencies[1]-frequencies[0])))
        peak_lists = {}
        for label, values in [('target',target),('best',best)]:
            peaks, _ = find_peaks(values, prominence=0.05*values.max(), distance=separation)
            peak_lists[label] = frequencies[peaks].tolist()
        validation = {
            'frequency_range':[0.1,30.0], 'frequency_count':48001,
            'objective_frequency_count':len(result['target_spectrum']),
            'objective_grid_rmse':result['spectrum_rmse'], 'fine_grid_rmse':fine_rmse,
            'gamma':config['physical']['gamma'],
            'peak_prominence_fraction':0.05, 'minimum_peak_separation':0.05,
            'detected_peak_frequencies':peak_lists,
            'elapsed_seconds':time.perf_counter()-started,
            'note':'Post-run diagnostic only. Optimization used its archived 6,001-point grid. This finer grid does not guarantee convergence for every possible narrow feature.',
        }
        np.savez_compressed(output/'frequency_validation.npz',frequencies=frequencies,
                            target_spectrum=target,best_spectrum=best)
        _write_json(output/'frequency_validation.json',validation)
        fig, ax = plt.subplots(figsize=(13,4), constrained_layout=True)
        ax.plot(frequencies,target,color='black',linewidth=1,label='Target')
        ax.plot(frequencies,best,'--',linewidth=1,label='Best found')
        ax.set(xlabel='Frequency',ylabel='FirstEELS',
               title=f'48,001-frequency verification: RMSE={fine_rmse:.6g}')
        ax.legend();ax.grid(alpha=0.2)
        fig.savefig(output/'frequency_validation.png',dpi=160)
        plt.close(fig)
        metadata = json.loads((output/'metadata.json').read_text())
        metadata.update(post_validation_status='complete',fine_grid_rmse=fine_rmse,
                        checkpoint_cache=dict(cache.stats),
                        artifacts=sorted(p.name for p in output.iterdir() if p.is_file()))
        _write_json(output/'metadata.json',metadata)
        log(f'POST-VALIDATION COMPLETE: fine-grid RMSE={fine_rmse:.10g}')
        job = json.loads((output/'job.json').read_text()) if (output/'job.json').exists() else {'pid': os.getpid()}
        job['status'] = 'complete'
        phase['value'] = 'complete'
        _write_json(output/'job.json',job)
    except BaseException as exc:
        if output_path.exists() and (output_path/'job.json').exists():
            job = json.loads((output_path/'job.json').read_text())
            job.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            _write_json(output_path/'job.json',job)
        if output is not None and (output/'metadata.json').exists():
            metadata = json.loads((output/'metadata.json').read_text())
            metadata.update(post_validation_status='failed',post_validation_error=str(exc))
            _write_json(output/'metadata.json',metadata)
        phase['value'] = 'failed'
        traceback.print_exc()
        raise
    finally:
        stop.set()
        thread.join()
        cache.close()
        if output_path.exists():
            _write_json(output_path/'heartbeat.json', {'utc': datetime.now(timezone.utc).isoformat(),
                'pid': os.getpid(), 'phase': phase['value'], 'cache': dict(cache.stats)})


if __name__ == '__main__':
    main()
