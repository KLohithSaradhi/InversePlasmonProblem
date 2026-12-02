"""Freeze, detach and resume the existing paired algorithm sweep.

Completed trials are retained. Interrupted trials replay their deterministic
search using the durable computation cache, including the passive MSE records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .algorithm_sweep import Sweep, now, write_json


def acquire_lock(root):
    root.parent.mkdir(parents=True,exist_ok=True)
    stream=(root.parent/('.'+root.name+'.lock')).open('a+')
    try:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError('A coordinator already holds this sweep lock; stop it before resuming') from None
    return stream


def verify_manifest(runtime):
    manifest=json.loads((runtime/'frozen_manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((runtime/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Frozen runtime was modified: {name}')


def freeze_runtime(config_path,runtime):
    from FastMapSolver.optimizer import _load_fastmap
    repo=Path(__file__).resolve().parents[2]
    plan=json.loads(config_path.read_text())
    base_path=Path(plan['base_config']).resolve()
    runtime.mkdir(parents=True,exist_ok=False)
    for folder in ('FastMapSolver','problems','solvers','explore/fastmap_distance','runs','tests'):
        for source in (repo/folder).rglob('*'):
            if source.is_file() and '__pycache__' not in source.parts and source.suffix in ('.py','.json','.md') and not {'data','analysis'}&set(source.relative_to(repo/folder).parts):
                target=runtime/source.relative_to(repo)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
    external=Path(_load_fastmap().__file__).parent
    for source in ([external/'fastmap.py'] if (external/'fastmap.py').exists() else external.rglob('*.py')):
        target=runtime/'fastmap_bbo'/('__init__.py' if source.name=='fastmap.py' else source.relative_to(external))
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    shutil.copyfile(config_path,runtime/'registered_plan.json')
    shutil.copyfile(base_path,runtime/'input_base.json')
    plan['base_config']=str(runtime/'input_base.json')
    write_json(runtime/'input_plan.json',plan)
    manifest={p.relative_to(runtime).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(runtime.rglob('*')) if p.is_file()}
    write_json(runtime/'frozen_manifest.json',manifest)
    verify_manifest(runtime)


class LongSweep(Sweep):
    def __init__(self,config_path,output,*,resume=False):
        root=Path(output).resolve()
        self._lock=acquire_lock(root)
        self._refresh_report=False
        self._prior_fine={}
        if not resume:
            super().__init__(config_path,root)
            self.state.update(execution_mode='frozen resumable runtime',runtime_directory=str(Path.cwd()))
            self.save()
            return
        self.root=root
        self.config_path=root/'config.json'
        self.config=json.loads(self.config_path.read_text())
        self.base=json.loads((root/'base_config.json').read_text())
        self.state=json.loads((root/'sweep.json').read_text())
        if self.state['status']=='complete':
            raise ValueError('Sweep is already complete')
        runtime=Path(self.state['runtime_directory'])
        if Path.cwd().resolve()!=runtime:
            raise ValueError('Resume through --launch --resume to use the frozen runtime')
        verify_manifest(runtime)
        if (self.config!=json.loads((runtime/'input_plan.json').read_text()) or
                self.base!=json.loads((runtime/'input_base.json').read_text())):
            raise ValueError('Archived plan/base differs from the frozen inputs')
        self.verify_sources()
        self.cpus=self.state['worker_cpus']
        if not set(self.cpus)<=set(os.sched_getaffinity(0)):
            raise ValueError('Recorded worker CPUs are unavailable on this host')
        os.sched_setaffinity(0,set(self.state['coordinator_affinity']))
        elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(self.state['started_utc'])).total_seconds()
        self.started=time.monotonic()-elapsed
        self.deadline=self.started+self.config['runtime_cap_seconds']
        if time.monotonic()>=self.deadline:
            raise ValueError('Original wall-time cap expired; no work was restarted')
        self.events=(root/'events.jsonl').open('a')
        self._prior_fine={j['name']:j for j in self.state['jobs'] if j['stage']=='fine'}
        self.state['jobs']=[j for j in self.state['jobs'] if j['stage']!='fine']
        self.state.update(status='running',pid=os.getpid())
        for key in ('error','finished_utc'):
            self.state.pop(key,None)
        (root/'STOP').unlink(missing_ok=True)
        self.state.setdefault('resumptions',[]).append({'utc':now(),'pid':os.getpid(),
            'completed_trials_preserved':sum(j['status']=='complete' for j in self.state['jobs'])})
        self.event('coordinator_resumed',completed_preserved=sum(j['status']=='complete' for j in self.state['jobs']))
        self.save()

    def verify_sources(self):
        from FastMapSolver.optimizer import _load_fastmap
        from FastMapSolver.run_io import _provenance
        local=Path(__file__).resolve().parents[2]
        external=Path(_load_fastmap().__file__).parent
        for name,digest in json.loads((self.root/'source_hashes.json').read_text()).items():
            path=(external/Path(name).relative_to('external_fastmap_bbo') if name.startswith('external_fastmap_bbo/') else local/name)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Recovery source mismatch: {name}')
        current=_provenance();previous=self.state['provenance']
        for key in ('python','numpy','torch','analysis_versions'):
            if current[key]!=previous[key]:raise ValueError(f'Recovery library mismatch: {key}')

    def schedule(self,stage,ids):
        existing=[j for j in self.state['jobs'] if j['stage']==stage]
        if existing:
            if {j['variant'] for j in existing}!=set(ids):raise ValueError('Scheduled variants differ from the saved stage')
            return existing
        return super().schedule(stage,ids)

    def prepare_attempt(self,job,*,fine=False):
        paths=([self.root/(job['name']+extension) for extension in ('.json','.npz')]
               if fine else [Path(job['output'])])
        paths += [self.root/'logs'/(job['name']+'.log'),self.root/'timing_events'/(job['name']+'.jsonl')]
        existing=[path for path in paths if path.exists()]
        if not existing:return
        attempt=self.root/'attempts'/job['name']/f"attempt_{len(job.get('attempts',[]))+1:03d}"
        attempt.mkdir(parents=True,exist_ok=False)
        record={key:value for key,value in job.items() if key!='attempts'}
        write_json(attempt/'job.json',record)
        for source in existing:shutil.move(str(source),str(attempt/source.name))
        if not fine:
            prior=attempt/Path(job['output']).name
            if (prior/'checkpoint.sqlite3').exists():job['recover_from']=str(prior)
        job.setdefault('attempts',[]).append({'archive':str(attempt),'previous_status':record['status'],
                                              'process_seconds':record.get('process_seconds')})
        for key in ('pid','command','started_utc','finished_utc','returncode','process_seconds','peak_loss','analysis_mse','peak_recall'):
            job.pop(key,None)
        job['status']='pending'

    def run_jobs(self,jobs,*,fine=False):
        if fine:
            for job in jobs:
                if job['name'] in self._prior_fine:job.update(self._prior_fine[job['name']])
        pending=[job for job in jobs if job['status']!='complete']
        for job in pending:self.prepare_attempt(job,fine=fine)
        self.save()
        return super().run_jobs(pending,fine=fine)

    def event(self,kind,**fields):
        super().event(kind,**fields)
        if kind=='job_finished':self._refresh_report=True

    def save(self):
        super().save()
        if self._refresh_report:
            self._refresh_report=False
            try:
                from .algorithm_sweep_report import report
                report(self.root)
            except Exception as error:
                write_json(self.root/'progress_report_error.json',{'utc':now(),'error':str(error)})


def launch(config,output,*,resume=False):
    runtime=output.parent/(output.name+'_runtime')
    with acquire_lock(output):
        if resume:
            verify_manifest(runtime)
        else:
            if output.exists():raise FileExistsError(output)
            if runtime.exists():
                # A short-lived execution host may end before its detached
                # child starts. Retry the already verified frozen bundle.
                verify_manifest(runtime)
                plan=json.loads(config.read_text())
                if (plan!=json.loads((runtime/'registered_plan.json').read_text()) or
                        json.loads(Path(plan['base_config']).read_text())!=json.loads((runtime/'input_base.json').read_text())):
                    raise ValueError('Existing frozen bundle has different inputs')
            else:
                freeze_runtime(config,runtime)
    command=[sys.executable,'-u','-m','explore.fastmap_distance.long_algorithm_sweep',
             '--config',str(runtime/'input_plan.json'),'--output',str(output)]
    if resume:command.append('--resume')
    environment={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1',
        'MPLCONFIGDIR':'/tmp/eels-100-mpl','MPLBACKEND':'Agg',
        'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with (runtime/'launcher.log').open('ab',buffering=0) as log:
        process=subprocess.Popen(command,cwd=runtime,env=environment,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'status':'launched','pid':process.pid,'output':str(output),
        'runtime':str(runtime),'log':str(runtime/'launcher.log'),'command':command},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('runs/algorithm_sweep_100.json'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--launch',action='store_true',help='Freeze code and launch a detached coordinator')
    parser.add_argument('--resume',action='store_true',help='Retain completed trials and replay incomplete checkpoints')
    args=parser.parse_args()
    if args.launch:
        launch(args.config.resolve(),args.output.resolve(),resume=args.resume)
    else:
        def terminate(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
        signal.signal(signal.SIGTERM,terminate)
        sweep=LongSweep(args.config,args.output,resume=args.resume)
        try:sweep.run()
        finally:sweep._lock.close()


if __name__=='__main__':main()
