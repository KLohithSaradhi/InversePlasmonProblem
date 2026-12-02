"""Equal-wall-time FastMap, random-hop and gradient-ranked-hop pilot."""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import io
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import subprocess
import sys
import time

import numpy as np
import torch
from FastMapSolver.optimizer import create_optimizer
from problems.plasmon.problem import PlasmonProblem
from .algorithm_sweep import now,write_json,physical_cores
from .gradient_moves import GradientOracle,ranked_hops


from experiment import BudgetExpired


from experiment import Trial


def prepare_cases(plan,base,root):
    folder=root/'cases';folder.mkdir()
    entries={}
    for n in plan['counts']:
        config=deepcopy(base['problem']);config.update(n_points=n,frequency_resolution=plan['true_frequency_count'],spectrum_backend='paired')
        problem=PlasmonProblem.from_config(config)
        positions=(problem.coordinates(base['target_positions']).numpy() if n==len(base['target_positions'][0]) else problem.coordinates(problem.sample(plan['target_seed'])).numpy())
        clock=time.perf_counter();spectrum=problem.spectrum(positions);seconds=time.perf_counter()-clock
        problem.target_spectrum=tuple(spectrum)
        path=folder/f'N_{n}.npz';np.savez_compressed(path,positions=positions,frequencies=problem.frequencies,spectrum=spectrum)
        entries[str(n)]={'path':str(path.resolve()),'target_forward_seconds':seconds,'target_positions':positions.tolist(),'objective':problem.objective_settings(),
                        'target_peak_count':len(problem._get_peak_objective().target_peaks),'target_self_loss':problem.score_spectrum(spectrum)['objective']}
    write_json(root/'cases.json',entries);return entries


def suite(config_path,root):
    from .descriptor_suite import source_snapshot
    from FastMapSolver.run_io import _provenance
    plan=json.loads(config_path.read_text());base=json.loads(Path(plan['base_config']).read_text())
    if base['problem']['physical']['q']!=1:raise ValueError('Pilot gradient requires q=1')
    root.mkdir(parents=True,exist_ok=False)
    for folder in ('trials','logs','validation'): (root/folder).mkdir()
    shutil_copy(config_path,root/'config.json');write_json(root/'base_config.json',base)
    source_snapshot(root);write_json(root/'provenance.json',_provenance())
    cpus,reserved=physical_cores(len(plan['seeds']));available=set(os.sched_getaffinity(0))-set(reserved)
    if len(cpus)<len(plan['seeds']):raise ValueError('One physical core per seed is required')
    if available:os.sched_setaffinity(0,available)
    cases=prepare_cases(plan,base,root);jobs=[]
    for index,seed in enumerate(plan['seeds']):
        block=[(n,method) for n in plan['counts'] for method in plan['methods']]
        random.Random(plan['screening_run_seed']+seed).shuffle(block)
        for n,method in block:
            name=f'N{n}_{method}_seed{seed}'
            jobs.append({'name':name,'n_points':n,'method':method,'seed':seed,'cpu':cpus[index],
                         'status':'pending','output':str((root/'trials'/name).resolve())})
    state={'status':'running','started_utc':now(),'worker_cpus':cpus,'reserved_cpu_siblings':reserved,'coordinator_cpus':sorted(os.sched_getaffinity(0)),
           'jobs':jobs,'plan_runs':len(jobs),'seconds_per_trial':plan['seconds_per_trial']}
    started=time.perf_counter();active={};pending=list(jobs)
    def save():
        state['elapsed_seconds']=time.perf_counter()-started;write_json(root/'suite.json',state)
        write_json(root/'heartbeat.json',{'utc':now(),'status':state['status'],'completed':sum(j['status']=='complete' for j in jobs),
            'failed':sum(j['status']=='failed' for j in jobs),'pending':len(pending),
            'active':[{'name':j['name'],'cpu':cpu,'process_seconds':time.perf_counter()-clock} for cpu,(process,j,log,clock) in active.items()]})
    try:
        while pending or active:
            if (root/'STOP').exists():raise KeyboardInterrupt('Pilot STOP requested')
            for cpu in cpus:
                if cpu in active:continue
                job=next((j for j in pending if j['cpu']==cpu),None)
                if job is None:continue
                pending.remove(job);log=(root/'logs'/(job['name']+'.log')).open('x')
                command=[sys.executable,'-u','-m','explore.fastmap_distance.gradient_pilot','--phase','trial','--config',str((root/'config.json').resolve()),
                    '--output',job['output'],'--master',str(root.resolve()),'--case',cases[str(job['n_points'])]['path'],
                    '--n',str(job['n_points']),'--method',job['method'],'--seed',str(job['seed']),'--cpu',str(cpu)]
                env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':'/tmp/eels-gradient-pilot-mpl'}
                clock=time.perf_counter();process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                job.update(status='running',started_utc=now(),pid=process.pid,command=command);active[cpu]=(process,job,log,clock)
                print(json.dumps({'event':'started','name':job['name'],'utc':now()}),flush=True)
            for cpu,(process,job,log,clock) in list(active.items()):
                code=process.poll()
                if code is None:continue
                log.close();job.update(status='complete' if code==0 else 'failed',returncode=code,process_seconds=time.perf_counter()-clock,finished_utc=now())
                print(json.dumps({'event':'finished','name':job['name'],'status':job['status'],'utc':now()}),flush=True);del active[cpu]
            save();time.sleep(.5)
        state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'complete_with_failures'
    except BaseException as failure:
        state.update(status='interrupted' if isinstance(failure,KeyboardInterrupt) else 'failed',error=str(failure))
        for process,job,log,clock in active.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGINT)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            log.close();job.update(status='interrupted',returncode=process.returncode,process_seconds=time.perf_counter()-clock)
        active.clear()
        for job in pending:job['status']='not_started'
        raise
    finally:
        state['finished_utc']=now();save()
        from .gradient_pilot_report import report
        report(root)


def shutil_copy(source,target):
    target.write_bytes(Path(source).read_bytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('suite','trial'),default='suite');parser.add_argument('--config',type=Path,default=Path('runs/gradient_pilot.json'))
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--master',type=Path);parser.add_argument('--case',type=Path)
    parser.add_argument('--n',type=int);parser.add_argument('--seed',type=int);parser.add_argument('--cpu',type=int);parser.add_argument('--method')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.cpu is not None:os.sched_setaffinity(0,{args.cpu})
    if args.phase=='suite':suite(args.config.resolve(),args.output.resolve())
    else:
        plan=json.loads(args.config.read_text());base=json.loads((args.master/'base_config.json').read_text())
        runner=Trial(plan,base,args.case,args.n,args.method,args.seed,args.output,args.master)
        result=runner.run();print(json.dumps({k:result[k] for k in ('status','best_objective','budgeted_evaluations','gradient_calls','proxy_seconds')}),flush=True)
        if result['status'] not in ('complete','search_exhausted'):raise SystemExit(1)


if __name__=='__main__':main()
