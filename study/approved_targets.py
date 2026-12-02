"""Schedule explicitly approved targets through the shared optimization CLI.

Workers execute main.py optimize. This coordinator contains no search or physics
implementation, and requires target IDs and an approval note on every invocation.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

from artifacts import now, physical_cores, source_snapshot, write_json
from configuration import load, validate

ROOT = Path(__file__).resolve().parents[1]


def optional_json(path):
    try:
        return load(path)
    except (OSError, ValueError):
        return {}


def report(output, jobs):
    """Read small run records and scalar logs, avoiding large diagnostic exports."""
    from study.presentation import style, BLUE, ORANGE
    import matplotlib.pyplot as plt
    style()
    figure, axes = plt.subplots(len(jobs), 2, figsize=(12, 3.4*len(jobs)),
                               squeeze=False, layout='constrained')
    rows = []
    for index, job in enumerate(jobs):
        directory = Path(job['output'])
        seed = job['seed']
        trial = directory/f'seed_{seed}/trial'
        state = optional_json(directory/f'seed_{seed}/run.json')
        metrics = state.get('objective_metrics') or {}
        row = dict(target_id=job['target_id'], status=job['status'],
                   evaluations=state.get('evaluations'), peak_loss=state.get('best_objective'),
                   peak_recall=metrics.get('peak_recall'),
                   matched_peaks=metrics.get('matched_peaks_within_tolerance'),
                   target_peaks=metrics.get('target_peak_count'),
                   analysis_mse=metrics.get('spectrum_mse'),
                   worker_wall_seconds=job.get('wall_seconds'),
                   seed_wall_seconds=state.get('wall_seconds'))
        fine = optional_json(directory/f'seed_{seed}/fine_check.json')
        if fine:
            row.update(fine_peak_loss=fine['metrics']['objective'],
                       fine_peak_recall=fine['metrics']['peak_recall'])
        rows.append(row)
        if not (trial/'best.npz').exists():continue
        with __import__('numpy').load(trial/'best.npz') as arrays:
            axes[index,0].plot(arrays['frequencies'], arrays['target_spectrum'],
                               color=ORANGE, label=f"Target {job['target_id']}")
            axes[index,0].plot(arrays['frequencies'], arrays['spectrum'],
                               color=BLUE, linestyle='--', label='Achieved')
        evaluations, losses = [], []
        with (trial/'evaluations.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['within_budget']:
                    evaluations.append(event['evaluation']);losses.append(event['best_objective'])
        axes[index,1].step(evaluations,losses,where='post',color=BLUE,
                           label=f"Target {job['target_id']}")
        axes[index,0].set(xlabel='Frequency (model units)',ylabel='FirstEELS (a.u.)')
        axes[index,1].set(xlabel='Unique objective evaluations',ylabel='Peak assignment loss')
        for axis in axes[index]:
            axis.grid(alpha=.15);axis.legend(frameon=False)
    with (output/'summary.csv').open('w',newline='') as stream:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    write_json(output/'summary.json',rows)
    for extension in ('png','pdf'):
        figure.savefig(output/f'comparison.{extension}',dpi=170,bbox_inches='tight')
    plt.close(figure)
    return rows


def coordinate(review_directory, output, approved_ids, approval_note, workers=5, resume=False):
    review_directory=Path(review_directory).resolve();output=Path(output).resolve()
    batch=load(review_directory/'review.json')
    available={entry['target_id']:entry for entry in batch['selected']}
    if not approved_ids or len(set(approved_ids))!=len(approved_ids):
        raise ValueError('Explicit distinct approved target IDs are required')
    if set(approved_ids)-set(available):raise ValueError('An approved target is not in this review batch')
    if not approval_note.strip():raise ValueError('A recorded user approval is required')
    cpus,_=physical_cores(min(workers,len(approved_ids)))
    if not cpus:raise RuntimeError('No physical CPU cores available')
    if resume:
        state=load(output/'batch.json');jobs=state['jobs']
        if sorted(j['target_id'] for j in jobs)!=sorted(approved_ids):
            raise ValueError('Resume target IDs differ from the saved batch')
        if (output/'STOP').exists():raise ValueError('Remove batch STOP before an explicit resume')
        for job in jobs:
            if job['status']!='complete':job.update(status='pending',resume=True)
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'configs').mkdir();(output/'logs').mkdir()
        jobs=[]
        for identifier in approved_ids:
            entry=available[identifier];review=Path(entry['directory'])
            config=validate(load(review/'optimization_config.json'))
            if len(config['run']['seeds'])!=1:raise ValueError('Review worker expects one approved seed')
            config['run'].update(record_embeddings=True,record_computation_events=True,
                                 fine_frequency_count=4001)
            config_path=output/'configs'/f'target_{identifier:03d}.json'
            write_json(config_path,config)
            job=dict(target_id=identifier,status='pending',seed=config['run']['seeds'][0],
                     evaluation_budget=config['run']['evaluation_budget'],config=str(config_path),
                     review_directory=str(review),output=str(output/f'target_{identifier:03d}'))
            jobs.append(job)
            target_review=load(review/'review.json')
            target_review.update(status='approved_by_user',approval_note=approval_note,
                                 approved_utc=now(),optimization_output=job['output'])
            write_json(review/'review.json',target_review)
        state=dict(status='running',started_utc=now(),approval_note=approval_note,
                   approved_target_ids=approved_ids,worker_cpus=cpus,jobs=jobs,
                   accounting='2000 unique true evaluations per target; cached queries free; MSE analysis only')
        write_json(output/'approval.json',dict(user_message=approval_note,target_ids=approved_ids,utc=now()))
        source_snapshot(output)
    batch.update(status='approved_by_user',approval_note=approval_note,
                 approved_target_ids=approved_ids,optimization_batch=str(output))
    write_json(review_directory/'review.json',batch)
    pending=[job for job in jobs if job['status']=='pending'];active={}
    started=time.perf_counter();last_print=0.;stopping=False
    state.update(status='running',worker_cpus=cpus)
    def save():
        progress=[]
        for job in jobs:
            heartbeat=optional_json(Path(job['output'])/f"seed_{job['seed']}/trial/heartbeat.json")
            evaluations=heartbeat.get('evaluations',0)
            progress.append(dict(target_id=job['target_id'],status=job['status'],
                evaluations=evaluations,evaluation_budget=job['evaluation_budget'],
                phase='finalizing' if job['status']=='running' and evaluations>=job['evaluation_budget'] else job['status'],
                estimated_search_seconds_remaining=heartbeat.get('estimated_remaining_seconds'),
                best_objective=heartbeat.get('best_objective')))
        state['elapsed_seconds']=time.perf_counter()-started
        write_json(output/'batch.json',state)
        write_json(output/'heartbeat.json',dict(utc=now(),status=state['status'],progress=progress,
                   completed=sum(j['status']=='complete' for j in jobs),total=len(jobs)))
        return progress
    try:
        while pending or active:
            if (output/'STOP').exists() and not stopping:
                stopping=True;state['status']='stopping'
                for process,job,log,clock in active.values():
                    Path(job['output']).mkdir(parents=True,exist_ok=True)
                    (Path(job['output'])/'STOP').touch()
                for job in pending:job['status']='not_started'
                pending.clear()
            for cpu in cpus:
                if cpu in active or not pending or stopping:continue
                job=pending.pop(0)
                command=['taskset','-c',str(cpu),sys.executable,'-u',str(ROOT/'main.py'),
                         'optimize',job['config']]
                if job.get('resume'):
                    marker=Path(job['output'])/'STOP';marker.unlink(missing_ok=True)
                    command+=['--resume',job['output']]
                else:command+=['--output',job['output']]
                log=(output/'logs'/f"target_{job['target_id']:03d}.log").open('a' if job.get('resume') else 'x')
                environment={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                    'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1',
                    'MPLCONFIGDIR':f"/tmp/plasmon-target-{job['target_id']}-plots"}
                clock=time.perf_counter()
                process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,
                                         stderr=subprocess.STDOUT,start_new_session=True)
                job.update(status='running',cpu=cpu,pid=process.pid,started_utc=now())
                active[cpu]=(process,job,log,clock)
                target_review=load(Path(job['review_directory'])/'review.json')
                target_review.update(status='optimization_running',optimization_started=True)
                write_json(Path(job['review_directory'])/'review.json',target_review)
                print(json.dumps(dict(event='started',target_id=job['target_id'],cpu=cpu,pid=process.pid)),flush=True)
            for cpu,(process,job,log,clock) in list(active.items()):
                code=process.poll()
                if code is None:continue
                log.close();saved=optional_json(Path(job['output'])/'run.json')
                job.update(status='complete' if code==0 and saved.get('status')=='complete' else 'interrupted' if stopping else 'failed',
                           returncode=code,finished_utc=now(),wall_seconds=time.perf_counter()-clock)
                write_json(Path(job['review_directory'])/'optimization_status.json',job)
                print(json.dumps(dict(event='finished',target_id=job['target_id'],status=job['status'],seconds=job['wall_seconds'])),flush=True)
                del active[cpu]
            progress=save()
            if time.perf_counter()-last_print>60:
                print(json.dumps(dict(event='progress',elapsed_seconds=state['elapsed_seconds'],targets=progress)),flush=True)
                last_print=time.perf_counter()
            if pending or active:time.sleep(5)
        state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'interrupted' if stopping else 'partial'
    except BaseException:
        state['status']='interrupted'
        for process,job,log,clock in active.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGINT)
        for process,job,log,clock in active.values():
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            log.close();job.update(status='interrupted',wall_seconds=time.perf_counter()-clock)
        raise
    finally:
        state['finished_utc']=now();save()
    report(output,jobs)
    print(json.dumps(dict(status=state['status'],output=str(output))),flush=True)
    return state['status']=='complete'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--approved-targets',type=int,nargs='+',required=True)
    parser.add_argument('--approval-note',required=True)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    success=coordinate(args.review_directory,args.output,args.approved_targets,args.approval_note,args.workers,args.resume)
    if not success:raise SystemExit(1)


if __name__=='__main__':main()
