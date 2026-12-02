"""One fixed algorithm configuration, with frozen code, checkpoints and live ETA."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

from .algorithm_sweep import now,write_json
from .long_algorithm_sweep import acquire_lock,freeze_runtime,verify_manifest


def json_rows(path):
    if not path.exists():return []
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-262144));lines=stream.read().splitlines()
    result=[]
    for line in lines:
        try:result.append(json.loads(line))
        except ValueError:pass
    return result


def report(root,state):
    text=['# Single 100-electron run','',f"Status: **{state['status']}**; phase: {state['phase']}.",'',
          'Fixed settings from the 10-electron confirmation winner: susceptibility distance and 16 evaluations per round. '
          'One seed, with peak loss as the sole objective; full-spectrum MSE is analysis-only.','']
    path=root/'trial/results.json'
    if path.exists():
        r=json.loads(path.read_text());m=json.loads((root/'trial/metadata.json').read_text())
        text += [f"Completed objective evaluations: {r['objective_evaluations']}.",
            f"Peak loss: {r['best_objective']:.8f}; analysis MSE: {r['spectrum_mse']:.8f}.",
            f"Strict recall: {r['objective_metrics']['peak_recall']:.1%}.",'']
        from .plot_descriptor_runs import individual_figure
        import matplotlib.pyplot as plt
        events=[json.loads(line) for line in (root/'trial/evaluations.jsonl').read_text().splitlines()]
        figure=individual_figure({'method':'susceptibility','seed':r['effective_settings']['run']['seed'],
            'target_index':0,'result':r,'metadata':m,'config':{},'events':events})
        figure.suptitle(f"{r['problem']['n_points']} electrons | susceptibility | 16 evaluations/round",fontsize=14)
        figure.savefig(root/'summary.png',dpi=160);figure.savefig(root/'summary.pdf');plt.close(figure)
        figure,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        axes[0].step([e['elapsed_seconds']/3600 for e in events],[e['best_objective'] for e in events],where='post')
        axes[0].set(xlabel='Recorded run hours',ylabel='Best peak loss',title='Active objective versus time')
        axes[1].scatter([e['evaluation'] for e in events],[e['spectrum_mse'] for e in events],s=10,alpha=.4,label='Candidate MSE')
        axes[1].plot([e['evaluation'] for e in events],[e['incumbent_spectrum_mse'] for e in events],label='Peak-selected incumbent MSE')
        axes[1].set(xlabel='Objective evaluations',ylabel='Original spectrum MSE',title='Analysis only; zero selection weight');axes[1].legend()
        for axis in axes:axis.grid(alpha=.2)
        figure.savefig(root/'timing_and_MSE.png',dpi=160);figure.savefig(root/'timing_and_MSE.pdf');plt.close(figure)
        text+=['[Run plot](summary.png) · [PDF](summary.pdf) · [Timing and analysis MSE](timing_and_MSE.png)','']
    fine=root/'fine_trial.json'
    if fine.exists():
        f=json.loads(fine.read_text());metrics=f['fine_objective_metrics']
        text += [f"Fine-grid ({f['frequency_count']:,} frequencies) peak loss: {f['fine_objective']:.8f}; "
                 f"strict recall: {metrics['peak_recall']:.1%}; analysis MSE: {metrics['spectrum_mse']:.8f}.",'']
    text+=['[Live progress and ETA](heartbeat.json) · [Exact config](config.json) · [State/timings](run.json)','',
           'This is a single fixed-setting trial, not a new configuration comparison. All interrupted attempts, checkpoint metrics, '
           'library/source provenance and timing events are retained.','']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')


def run(plan_path,root,*,resume=False):
    from .descriptor_suite import trial,fine_finalist,source_snapshot
    from FastMapSolver.run_io import _provenance
    import torch
    torch.set_num_threads(1)
    lock=acquire_lock(root)
    runtime=Path.cwd().resolve();verify_manifest(runtime)
    plan=json.loads(plan_path.read_text());base=json.loads(Path(plan['base_config']).read_text())
    if resume:
        state=json.loads((root/'run.json').read_text())
        if state['status']=='complete':raise ValueError('Run is already complete')
        if (json.loads((root/'config.json').read_text())!=base or state['runtime_directory']!=str(runtime)):
            raise ValueError('Recovery input/runtime mismatch')
        provenance=_provenance()
        for key in ('python','numpy','torch','analysis_versions'):
            if provenance[key]!=state['provenance'][key]:raise ValueError(f'Recovery library mismatch: {key}')
        state.setdefault('resumptions',[]).append({'utc':now(),'previous_phase':state['phase']})
        (root/'STOP').unlink(missing_ok=True)
    else:
        root.mkdir(parents=True,exist_ok=False);(root/'attempts').mkdir();(root/'validation').mkdir()
        shutil.copyfile(plan_path,root/'plan.json');shutil.copyfile(plan['base_config'],root/'config.json')
        source_snapshot(root)
        state={'status':'running','phase':'starting','started_utc':now(),'provenance':_provenance(),
               'runtime_directory':str(runtime),'phases':[]}
    started=time.monotonic()-(datetime.now(timezone.utc)-datetime.fromisoformat(state['started_utc'])).total_seconds()
    deadline=started+plan['runtime_cap_seconds']
    if time.monotonic()>=deadline:raise ValueError('Original run wall-time cap expired')
    state.update(status='running',pid=os.getpid(),cpu=plan.get('cpu',2))
    state.pop('error',None);state.pop('finished_utc',None)
    os.sched_setaffinity(0,{state['cpu']})
    done=threading.Event()
    def save():
        state['elapsed_seconds']=time.monotonic()-started;write_json(root/'run.json',state)
    def pulse():
        while not done.is_set():
            rows=json_rows(root/'trial/evaluations.jsonl');last=rows[-1] if rows else {}
            timing=json_rows(root/'timing_events.jsonl')
            durations=[r['seconds'] for r in timing if r.get('operation')=='objective' and r.get('status')=='complete' and r.get('seconds',0)>1]
            seconds=statistics.median(durations[-8:]) if durations else plan['estimated_spectrum_seconds']
            count=last.get('evaluation',0);budget=base['solver']['run']['evaluation_budget']
            fine_count=plan.get('final_validation_frequency_count',0)
            remaining_spectra=max(0,budget-count)+1+2*fine_count/base['problem']['frequency_resolution']
            if not count:remaining_spectra+=1
            estimate=seconds*remaining_spectra if state['phase']=='optimisation' else None
            write_json(root/'heartbeat.json',{'utc':now(),'status':state['status'],'phase':state['phase'],
                'elapsed_seconds':time.monotonic()-started,'evaluations':count,'evaluation_budget':budget,
                'best_peak_loss':last.get('best_objective'),'incumbent_analysis_MSE':last.get('incumbent_spectrum_mse'),
                'observed_seconds_per_objective':statistics.median(durations[-8:]) if durations else None,
                'estimated_remaining_hours':estimate/3600 if estimate is not None else None,
                'ETA_note':'Rolling median of up to eight uncached objective times; includes final verification and fine check. Initial estimate uses calibration.'})
            if (root/'STOP').exists() or time.monotonic()>=deadline:
                os.kill(os.getpid(),signal.SIGINT);return
            done.wait(1)
    def phase(label,function):
        state['phase']=label;entry={'name':label,'started_utc':now(),'status':'running'}
        state['phases'].append(entry);save();clock=time.monotonic()
        try:function();entry['status']='complete'
        except BaseException:entry['status']='interrupted';raise
        finally:entry.update(seconds=time.monotonic()-clock,finished_utc=now());save()
    thread=threading.Thread(target=pulse,daemon=True)
    try:
        save();thread.start()
        trialdir=root/'trial';result=trialdir/'results.json';meta=trialdir/'metadata.json'
        complete=result.exists() and meta.exists() and json.loads(meta.read_text())['status']=='complete'
        if not complete:
            previous=None
            if trialdir.exists():
                attempt=root/'attempts'/f"attempt_{len(list((root/'attempts').glob('attempt_*')))+1:03d}"
                attempt.mkdir();shutil.move(str(trialdir),str(attempt/'trial'))
                if (root/'timing_events.jsonl').exists():shutil.move(str(root/'timing_events.jsonl'),str(attempt/'timing_events.jsonl'))
                previous=attempt/'trial' if (attempt/'trial/checkpoint.sqlite3').exists() else None
            phase('optimisation',lambda:trial(root/'config.json',trialdir,root/'timing_events.jsonl',recover_from=previous))
        fine_count=plan.get('final_validation_frequency_count',0)
        if fine_count and not (root/'fine_trial.json').exists():
            partial=root/'fine_trial.npz'
            if partial.exists():
                attempt=root/'attempts'/f'fine_{len(list((root/"attempts").glob("fine_*")))+1:03d}'
                attempt.mkdir();shutil.move(str(partial),str(attempt/partial.name))
            phase('fine_verification',lambda:fine_finalist(root,trialdir,fine_count))
        state['status']='complete';state['phase']='complete'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        raise
    finally:
        done.set();thread.join(timeout=3)
        state['finished_utc']=now();save()
        write_json(root/'heartbeat.json',{'utc':now(),'status':state['status'],'phase':state['phase'],'elapsed_seconds':state['elapsed_seconds']})
        try:report(root,state)
        finally:lock.close()


def launch(plan,root,*,resume=False):
    runtime=root.parent/(root.name+'_runtime')
    with acquire_lock(root):
        if resume:verify_manifest(runtime)
        else:
            if root.exists():raise FileExistsError(root)
            freeze_runtime(plan,runtime)
    command=[sys.executable,'-u','-m','explore.fastmap_distance.single_algorithm_run','--plan',str(runtime/'input_plan.json'),'--output',str(root)]
    if resume:command.append('--resume')
    env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':'/tmp/eels-single100-mpl',
         'MPLBACKEND':'Agg','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with (runtime/'launcher.log').open('ab',buffering=0) as log:
        process=subprocess.Popen(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    print(json.dumps({'status':'launched','pid':process.pid,'output':str(root),'runtime':str(runtime)},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('runs/algorithm_100_best_plan.json'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--launch',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.launch:launch(args.plan.resolve(),args.output.resolve(),resume=args.resume)
    else:
        def terminate(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
        signal.signal(signal.SIGTERM,terminate)
        run(args.plan.resolve(),args.output.resolve(),resume=args.resume)


if __name__=='__main__':main()
