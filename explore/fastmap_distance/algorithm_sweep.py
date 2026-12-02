"""Bounded, paired algorithm-configuration sweep with peak loss held fixed.

Each seed has a dedicated physical CPU; its configurations run serially in a
randomized order. Seed blocks run concurrently, with no shared optimizer state.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    """Hash large artifacts without materializing the file in memory."""
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    try:
        # Streaming avoids allocating a second full copy of large diagnostics
        # and keeps individual filesystem writes bounded on mounted drives.
        with temporary.open('w', buffering=1024 * 1024) as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def merged(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def physical_cores(limit):
    """One available logical CPU per physical core; never share SMT siblings."""
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = (int((topology/'physical_package_id').read_text()), int((topology/'core_id').read_text()))
        groups.setdefault(key, []).append(cpu)
    # Prefer a common topology class (SMT-capable cores) on heterogeneous hosts.
    order = sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    selected = order[:limit]
    return [cpus[0] for _, cpus in selected], [cpu for _, cpus in selected for cpu in cpus]


def validate_plan(config, base):
    cap = config['runtime_cap_seconds']
    if isinstance(cap,bool) or not isinstance(cap,(int,float)) or not math.isfinite(cap) or cap<=0:
        raise ValueError('runtime cap must be finite and positive')
    variants = config['variants']
    ids = [v['id'] for v in variants]
    if len(ids) != len(set(ids)) or 'baseline' not in ids:
        raise ValueError('variant IDs must be unique and contain baseline')
    if any(not re.fullmatch(r'[a-z][a-z0-9_]*', value) for value in ids):
        raise ValueError('variant IDs must be safe lowercase identifiers')
    if next(v for v in variants if v['id']=='baseline')['overrides']:
        raise ValueError('baseline must not have overrides')
    if base['problem'].get('objective', {}).get('type') != 'peaks':
        raise ValueError('algorithm sweep requires the existing peak objective')
    if config['distance'] != {'type':'susceptibility'}:
        raise ValueError('this sweep holds the selected susceptibility distance fixed')
    sets = []
    for stage in ('screening','confirmation'):
        seeds = config[stage]['seeds']
        if not seeds or len(seeds)!=len(set(seeds)) or any(type(s) is not int or s<0 for s in seeds):
            raise ValueError('stage seeds must be distinct nonnegative integers')
        if type(config[stage]['evaluation_budget']) is not int or config[stage]['evaluation_budget']<1:
            raise ValueError('evaluation budgets must be positive integers')
        sets.append(set(seeds))
    if sets[0] & sets[1]:
        raise ValueError('confirmation seeds must be held out from screening')
    if not 1 <= config['confirmation']['challengers'] < len(variants):
        raise ValueError('invalid challenger count')
    for variant in variants:
        overrides = variant['overrides']
        if set(overrides)-{'pool_size','embedding','search','sampling'}:
            raise ValueError('variants may change algorithm settings only')
        trial = build_trial(base, config, variant, config['screening']['seeds'][0], 'screening')
        search = trial['solver']['search']
        if not 1 <= search['num_starts'] <= trial['solver']['pool_size']:
            raise ValueError('search starts must fit in the pool')
        if search['round_evaluation_budget'] < search['num_starts']:
            raise ValueError('round budget must cover starts')


def preflight(config, base):
    """Validate every resolved configuration using the actual external schema."""
    from FastMapSolver.optimizer import _load_fastmap
    from FastMapSolver.sampling import GridSamplingConfig
    from FastMapSolver.distance import make_distance
    from problems.plasmon.problem import PlasmonProblem
    fastmap = _load_fastmap()
    from fastmap_bbo.config import build_config
    for variant in config['variants']:
        for stage in ('screening','confirmation'):
            trial = build_trial(base,config,variant,config[stage]['seeds'][0],stage)
            solver = trial['solver']
            build_config({'optimizer':'hierarchical_local_search','run':solver['run'],
                          'search':solver['search'],'embedding':solver['embedding']},fastmap.HierarchicalLocalSearchConfig)
            GridSamplingConfig(**solver['sampling'])
            make_distance(PlasmonProblem.from_config(trial['problem']),solver['distance'])


def build_trial(base, plan, variant, seed, stage):
    result = deepcopy(base)
    result['torch_threads'] = 1
    result['solver'] = merged(result['solver'], variant['overrides'])
    result['solver']['distance'] = deepcopy(plan['distance'])
    result['solver']['run'].update(seed=seed, evaluation_budget=plan[stage]['evaluation_budget'], cache_objectives=True)
    return result


def select_challengers(records, expected_seeds, count):
    """Rank complete seed blocks using peak loss alone; MSE is never inspected."""
    from statistics import mean, median
    groups = {}
    for row in records:
        if row['status']=='complete':
            groups.setdefault(row['variant'], []).append(row)
    eligible = []
    for name, rows in groups.items():
        if {r['seed'] for r in rows} == set(expected_seeds) and len(rows)==len(expected_seeds):
            scores = [r['peak_loss'] for r in rows]
            eligible.append({'variant':name, 'mean_peak_loss':mean(scores), 'median_peak_loss':median(scores)})
    ranking = sorted(eligible, key=lambda r:(r['mean_peak_loss'],r['median_peak_loss'],r['variant']))
    if not any(r['variant']=='baseline' for r in ranking):
        raise ValueError('baseline seed block did not complete')
    selected = [r['variant'] for r in ranking if r['variant']!='baseline'][:count]
    if len(selected)!=count:
        raise ValueError('not enough complete challengers for confirmation')
    return ['baseline', *selected], ranking


class Sweep:
    def __init__(self, config_path, output):
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text())
        self.base = json.loads(Path(self.config['base_config']).read_text())
        validate_plan(self.config, self.base)
        preflight(self.config,self.base)
        self.root = Path(output).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ('configs','trials','logs','timing_events','validation'):
            (self.root/name).mkdir()
        (self.root/'config.json').write_bytes(self.config_path.read_bytes())
        write_json(self.root/'base_config.json',self.base)
        maximum_seeds = max(len(self.config[s]['seeds']) for s in ('screening','confirmation'))
        self.cpus, reserved = physical_cores(maximum_seeds)
        if not self.cpus:
            raise RuntimeError('no physical cores available')
        available = set(os.sched_getaffinity(0))-set(reserved)
        if available:
            os.sched_setaffinity(0, available)
        self.started = time.monotonic()
        self.deadline = self.started+self.config['runtime_cap_seconds']
        from .descriptor_suite import source_snapshot
        from FastMapSolver.run_io import _provenance
        self.state = {'status':'running','started_utc':now(),'pid':os.getpid(),
                      'runtime_cap_seconds':self.config['runtime_cap_seconds'],'worker_cpus':self.cpus,
                      'reserved_sibling_cpus':reserved,'coordinator_affinity':sorted(os.sched_getaffinity(0)),
                      'provenance':_provenance(),'jobs':[],'config_source':str(self.config_path)}
        source_snapshot(self.root)
        self.events = (self.root/'events.jsonl').open('x')
        self.save()

    def save(self):
        self.state['elapsed_seconds'] = time.monotonic()-self.started
        write_json(self.root/'sweep.json',self.state)

    def event(self, kind, **fields):
        row = {'utc':now(),'elapsed_seconds':time.monotonic()-self.started,'event':kind,**fields}
        self.events.write(json.dumps(row,allow_nan=False)+'\n');self.events.flush()
        print(json.dumps(row),flush=True)

    def schedule(self, stage, ids):
        by_id = {v['id']:v for v in self.config['variants']}
        jobs = []
        for offset, seed in enumerate(self.config[stage]['seeds']):
            order = list(ids)
            random.Random(self.config['seed']+seed+(stage=='confirmation')*10000).shuffle(order)
            for name in order:
                label = f'{stage}_{name}_seed{seed}'
                config_path = self.root/'configs'/f'{label}.json'
                write_json(config_path,build_trial(self.base,self.config,by_id[name],seed,stage))
                job = {'name':label,'stage':stage,'variant':name,'label':by_id[name]['label'],'seed':seed,
                       'cpu':self.cpus[offset%len(self.cpus)],'config':str(config_path),
                       'output':str(self.root/'trials'/label),'status':'pending',
                       'evaluation_budget':self.config[stage]['evaluation_budget']}
                jobs.append(job)
        self.state['jobs'].extend(jobs);self.save()
        return jobs

    def run_jobs(self, jobs, *, fine=False):
        pending = list(jobs)
        active = {}
        last_heartbeat = 0.
        env = {**os.environ,'MPLCONFIGDIR':'/tmp/eels-algorithm-sweep-mpl','MPLBACKEND':'Agg',
               'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        try:
            while pending or active:
                if (self.root/'STOP').exists():
                    raise KeyboardInterrupt('STOP file requested an orderly interruption')
                if time.monotonic()>=self.deadline:
                    for job in pending:
                        job['status']='not_started_runtime_cap'
                    self.event('runtime_cap',active=[j[1]['name'] for j in active.values()])
                    for process, job, log, clock in active.values():
                        os.killpg(process.pid,signal.SIGINT)
                    cleanup = time.monotonic()+8
                    for process,job,log,clock in active.values():
                        try:
                            process.wait(timeout=max(.01,cleanup-time.monotonic()))
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid,signal.SIGKILL);process.wait()
                        job.update(status='runtime_cap',process_seconds=time.monotonic()-clock,returncode=process.returncode)
                        log.close()
                    active.clear();self.save();return False
                for cpu in self.cpus:
                    if cpu in active:
                        continue
                    job = next((j for j in pending if j['cpu']==cpu),None)
                    if job is None:
                        continue
                    pending.remove(job)
                    command = [sys.executable,'-u','-m','explore.fastmap_distance.algorithm_sweep',
                               '--phase','fine' if fine else 'trial','--cpu',str(cpu),
                               '--config',job['config'],'--output',job['output']]
                    if fine:
                        command.extend(['--run-dir',job['run_dir']])
                    else:
                        command.extend(['--events',str(self.root/'timing_events'/f"{job['name']}.jsonl")])
                        if job.get('recover_from'):
                            command.extend(['--recover-from',job['recover_from']])
                    log = (self.root/'logs'/f"{job['name']}.log").open('x')
                    clock = time.monotonic()
                    process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    job.update(status='running',pid=process.pid,started_utc=now(),command=command)
                    active[cpu] = process,job,log,clock
                    self.event('job_started',name=job['name'],cpu=cpu);self.save()
                for cpu,(process,job,log,clock) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    job.update(status='complete' if code==0 else 'failed',returncode=code,
                               process_seconds=time.monotonic()-clock,finished_utc=now())
                    result_file = Path(job['output'])/'results.json'
                    if not fine and result_file.exists():
                        result = json.loads(result_file.read_text())
                        job.update(peak_loss=result['best_objective'],analysis_mse=result['spectrum_mse'],
                                   peak_recall=result['objective_metrics']['peak_recall'])
                    self.event('job_finished',name=job['name'],status=job['status'],
                               seconds=job['process_seconds'],peak_loss=job.get('peak_loss'))
                    del active[cpu];self.save()
                if time.monotonic()-last_heartbeat>=10:
                    write_json(self.root/'heartbeat.json',{'utc':now(),'status':'running',
                        'remaining_seconds':max(0,self.deadline-time.monotonic()),
                        'active':[{'name':j[1]['name'],'cpu':cpu,'process_seconds':time.monotonic()-j[3]} for cpu,j in active.items()],
                        'completed':sum(j['status']=='complete' for j in self.state['jobs']),
                        'failed':sum(j['status']=='failed' for j in self.state['jobs'])})
                    last_heartbeat = time.monotonic()
                time.sleep(.3)
        except BaseException:
            for process,job,log,clock in active.values():
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGINT)
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                job.update(status='interrupted',process_seconds=time.monotonic()-clock)
                log.close()
            self.save();raise
        return True

    def run(self):
        try:
            screening = self.schedule('screening',[v['id'] for v in self.config['variants']])
            if not self.run_jobs(screening):
                self.state['status']='runtime_cap';return
            selected, ranking = select_challengers(screening,self.config['screening']['seeds'],self.config['confirmation']['challengers'])
            write_json(self.root/'selection.json',{'selected':selected,'ranking':ranking,
                'criterion':'mean peak loss, then median peak loss, then variant ID',
                'MSE_used_for_selection':False,'confirmation_seeds':self.config['confirmation']['seeds']})
            self.event('challengers_selected',selected=selected)
            confirmation = self.schedule('confirmation',selected)
            if not self.run_jobs(confirmation):
                self.state['status']='runtime_cap';return
            _, rankings = select_challengers(confirmation,self.config['confirmation']['seeds'],min(2,len(selected)-1))
            winner = rankings[0]['variant']
            control = 'baseline' if winner!='baseline' else next(r['variant'] for r in rankings if r['variant']!='baseline')
            self.state['confirmation_winner'] = winner
            fine = []
            for index, variant in enumerate((winner,control)):
                candidates = [j for j in confirmation if j['variant']==variant and j['status']=='complete']
                best = min(candidates,key=lambda j:j['peak_loss'])
                fine.append({'name':'fine_'+best['name'],'stage':'fine','variant':variant,'seed':best['seed'],
                             'config':str(self.root/'config.json'),'output':str(self.root),
                             'run_dir':best['output'],'cpu':self.cpus[index%len(self.cpus)],'status':'pending'})
            self.state['jobs'].extend(fine);self.save()
            finished = self.run_jobs(fine,fine=True)
            self.state['status'] = ('runtime_cap' if not finished else
                                   'complete_with_failures' if any(j['status']=='failed' for j in self.state['jobs']) else 'complete')
        except BaseException as error:
            self.state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            raise
        finally:
            self.state['finished_utc']=now();self.save()
            write_json(self.root/'heartbeat.json',{'utc':now(),'status':self.state['status'],'active':[]})
            from .algorithm_sweep_report import report
            try:
                report(self.root)
            except BaseException as error:
                write_json(self.root/'report_error.json',{'error':str(error)})
                raise
            finally:
                self.events.close()
                print(f'Sweep directory: {self.root}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('sweep','trial','fine','report'),default='sweep')
    parser.add_argument('--config',type=Path,default=Path('runs/algorithm_sweep.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--recover-from',type=Path)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    if args.phase=='sweep':
        Sweep(args.config,args.output).run()
    elif args.phase=='trial':
        from .descriptor_suite import trial
        trial(args.config,args.output,args.events,recover_from=args.recover_from)
    elif args.phase=='fine':
        from .descriptor_suite import fine_finalist
        config = json.loads(args.config.read_text())
        fine_finalist(args.output,args.run_dir,config['final_validation_frequency_count'])
    else:
        from .algorithm_sweep_report import report
        report(args.output)


if __name__=='__main__':
    main()
