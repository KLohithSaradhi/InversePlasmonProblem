"""Equal-wall-time optimization comparison varying only FastMap dimensions."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from problems.plasmon.problem import PlasmonProblem
from .gradient_pilot import Trial
from .algorithm_sweep import now,write_json,physical_cores
from .long_algorithm_sweep import acquire_lock


DISTANCE_KINDS=('susceptibility','bare_transitions')


from experiment import dimension_base


from experiment import DimensionTrial


def prepare_cases(plan,base,root,reference_root):
    folder=root/'cases';folder.mkdir();records={}
    source=reference_root/plan['reference_cases_directory']
    for n in plan['counts']:
        original=source/f'N_{n}.npz';target=folder/original.name;shutil.copy2(original,target)
        with np.load(target) as a:positions=a['positions'].copy();frequencies=a['frequencies'].copy();spectrum=a['spectrum'].copy()
        config=deepcopy(base['problem']);config.update(n_points=n,spectrum_backend='paired',frequency_resolution=plan['true_frequency_count'])
        p=PlasmonProblem.from_config(config);p.target_spectrum=tuple(spectrum)
        np.testing.assert_allclose(p.frequencies,frequencies,rtol=0,atol=0)
        clock=time.perf_counter();verified=p.spectrum(positions);seconds=time.perf_counter()-clock
        np.testing.assert_allclose(verified,spectrum,rtol=1e-8,atol=1e-10)
        records[str(n)]={'path':str(target.resolve()),'source':str(original.resolve()),
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'common_target_verification_seconds':seconds,
            'target_peak_count':len(p._get_peak_objective().target_peaks),'target_self_peak_loss':p.score_spectrum(spectrum)['objective']}
    write_json(root/'cases.json',records);return records


def suite(config_path,root,reference_root):
    from .descriptor_suite import source_snapshot
    from FastMapSolver.run_io import _provenance
    lock=acquire_lock(root)
    plan=json.loads(config_path.read_text());base=json.loads(Path(plan['base_config']).read_text())
    distances=plan.get('distances',[base['solver']['distance']['type']])
    if not distances or len(set(distances))!=len(distances):raise ValueError('Distance kinds must be nonempty and unique')
    for kind in distances:dimension_base(base,3,kind)
    if len(set(plan['dimensions']))!=len(plan['dimensions']):raise ValueError('Dimension counts must be unique')
    for d in plan['dimensions']:dimension_base(base,d)
    root.mkdir(parents=True,exist_ok=False)
    for name in ['trials','logs','validation']:(root/name).mkdir()
    shutil.copy2(config_path,root/'config.json');write_json(root/'base_config.json',base)
    source_snapshot(root);write_json(root/'provenance.json',_provenance())
    cpus,reserved=physical_cores(len(plan['seeds']))
    if len(cpus)<len(plan['seeds']):raise RuntimeError('Need one physical core per matched seed')
    available=set(os.sched_getaffinity(0))-set(reserved)
    if available:os.sched_setaffinity(0,available)
    cases=prepare_cases(plan,base,root,reference_root);jobs=[]
    for cpu,seed in zip(cpus,plan['seeds']):
        block=[(n,d,kind) for n in plan['counts'] for d in plan['dimensions'] for kind in distances]
        random.Random(plan['screening_run_seed']+seed).shuffle(block)
        for n,d,kind in block:
            name=f'N{n}_{kind}_d{d}_seed{seed}' if len(distances)>1 else f'N{n}_d{d}_seed{seed}'
            jobs.append({'name':name,'n_points':n,'dimensions':d,'distance_kind':kind,'seed':seed,'cpu':cpu,
                'status':'pending','output':str((root/'trials'/name).resolve())})
    state={'status':'running','started_utc':now(),'worker_cpus':cpus,'reserved_cpu_siblings':reserved,
        'coordinator_cpus':sorted(os.sched_getaffinity(0)),'jobs':jobs,'plan_runs':len(jobs),'seconds_per_trial':plan['seconds_per_trial']}
    pending=list(jobs);active={};started=time.perf_counter()
    def save():
        state['elapsed_seconds']=time.perf_counter()-started;write_json(root/'suite.json',state)
        durations=[j['process_seconds'] for j in jobs if j['status']=='complete']
        typical=float(np.mean(durations)) if durations else plan['seconds_per_trial']+3
        remaining=max([sum(j['cpu']==cpu for j in pending)*typical+
            (max(0,typical-(time.perf_counter()-active[cpu][3])) if cpu in active else 0) for cpu in cpus],default=0)
        write_json(root/'heartbeat.json',{'utc':now(),'status':state['status'],'completed':sum(j['status']=='complete' for j in jobs),
            'failed':sum(j['status']=='failed' for j in jobs),'pending':len(pending),'estimated_search_seconds_remaining':remaining,
            'active':[{'name':j['name'],'cpu':cpu,'process_seconds':time.perf_counter()-clock} for cpu,(process,j,log,clock) in active.items()]})
    try:
        while pending or active:
            if (root/'STOP').exists():raise KeyboardInterrupt('Dimension comparison STOP requested')
            for cpu in cpus:
                if cpu in active:continue
                job=next((j for j in pending if j['cpu']==cpu),None)
                if job is None:continue
                pending.remove(job);log=(root/'logs'/(job['name']+'.log')).open('x')
                command=[sys.executable,'-u','-m','explore.fastmap_distance.dimension_optimization','--phase','trial',
                    '--config',str((root/'config.json').resolve()),'--output',job['output'],'--master',str(root.resolve()),
                    '--case',cases[str(job['n_points'])]['path'],'--n',str(job['n_points']),'--dimensions',str(job['dimensions']),
                    '--seed',str(job['seed']),'--cpu',str(cpu),'--distance-kind',job['distance_kind']]
                env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':'/tmp/eels-dimension-optimization-mpl'}
                clock=time.perf_counter();process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                job.update(status='running',started_utc=now(),pid=process.pid,command=command);active[cpu]=(process,job,log,clock)
                print(json.dumps({'event':'started','name':job['name'],'utc':now()}),flush=True)
            for cpu,(process,job,log,clock) in list(active.items()):
                code=process.poll()
                if code is None:continue
                log.close();job.update(status='complete' if code==0 else 'failed',returncode=code,
                    process_seconds=time.perf_counter()-clock,finished_utc=now())
                print(json.dumps({'event':'finished','name':job['name'],'status':job['status'],'utc':now()}),flush=True);del active[cpu]
            save();time.sleep(.5)
        state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'complete_with_failures'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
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
        if len(distances)>1:
            from .distance_dimension_report import report
        else:
            from .dimension_optimization_report import report
        report(root)
        lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['suite','trial'],default='suite')
    p.add_argument('--config',type=Path,default=Path('runs/embedding_dimension_comparison.json'));p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reference-root',type=Path,default=Path.cwd());p.add_argument('--master',type=Path);p.add_argument('--case',type=Path)
    p.add_argument('--n',type=int);p.add_argument('--dimensions',type=int);p.add_argument('--seed',type=int);p.add_argument('--cpu',type=int)
    p.add_argument('--distance-kind',choices=DISTANCE_KINDS)
    a=p.parse_args();torch.set_num_threads(1)
    if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
    if a.phase=='suite':suite(a.config.resolve(),a.output.resolve(),a.reference_root.resolve())
    else:
        plan=json.loads(a.config.read_text());base=json.loads((a.master/'base_config.json').read_text())
        result=DimensionTrial(plan,base,a.case,a.n,a.dimensions,a.seed,a.output,a.master,a.distance_kind).run()
        print(json.dumps({k:result[k] for k in ['status','dimensions','best_objective','budgeted_evaluations','verified_peak_loss']}),flush=True)
        if result['status']!='complete':raise SystemExit(1)

if __name__=='__main__':main()
