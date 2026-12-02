"""Single execution path for configured runs and sweeps."""
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from contextlib import redirect_stdout,redirect_stderr,nullcontext
import itertools,json,shutil,time,uuid
import numpy as np
import torch
from configuration import normalize,load,validate
from artifacts import write_json,now,source_snapshot,merged
from problem import PlasmonProblem
from experiment import ExperimentTrial

def make_target(cfg):
    problem=PlasmonProblem.from_config(cfg['problem'])
    positions=None
    if 'target_spectrum' in cfg:target=np.asarray(cfg['target_spectrum'],dtype=float)
    else:
        positions=problem.coordinates(cfg['target_positions'] if 'target_positions' in cfg else problem.sample(cfg['target_seed'])).numpy()
        target=problem.spectrum(positions)
    problem.target_spectrum=tuple(target)
    # Validate dimensions/finite values for supplied spectra through the common problem.
    problem=PlasmonProblem.from_config(dict(problem.to_config(),target_spectrum=list(target)))
    return problem,positions,np.asarray(target)

def run_case(config,seed,output,master,restore=None):
    cfg=normalize(config);cfg['run']['seeds']=[seed];root=Path(output);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(cfg['run']['threads']);started=time.perf_counter()
    state=dict(status='running',seed=seed,started_utc=now(),solver=cfg['solver']['type'])
    write_json(root/'run.json',state);write_json(root/'config.json',cfg);source_snapshot(root)
    try:
        with (root/'run.log').open('w') as log,redirect_stdout(log),redirect_stderr(log):
            target_clock=time.perf_counter()
            problem,positions,target=make_target(cfg)
            state['target_generation_seconds']=time.perf_counter()-target_clock
            case=root/'case.npz';np.savez_compressed(case,positions=positions if positions is not None else np.empty((problem.n_dimensions,0)),spectrum=target,frequencies=problem.frequencies)
            method=cfg['solver']['type']
            if method=='staged_reconstruction':
                result=run_staged(cfg,problem,positions,target,seed,root)
            else:
                base=deepcopy(cfg);base['problem']['spectrum_backend']=problem.spectrum_backend;solver=base['solver'];solver.pop('type');experimental=solver.pop('experimental',{})
                solver['run']={'seed':seed,'evaluation_budget':cfg['run']['evaluation_budget'],'cache_objectives':True}
                plan=dict(evaluation_budget=cfg['run']['evaluation_budget'],seconds_per_trial=cfg['run']['wall_time_limit_seconds'],true_frequency_count=len(problem.frequencies),round_evaluation_budget=solver['search']['round_evaluation_budget'],record_embeddings=cfg['run'].get('record_embeddings',True),warm_start_evaluations=cfg['run'].get('warm_start_evaluations',4 if method in ('random_hops','gradient_hops') else 0),method=method,hops_per_batch=3,fastmap_exploration_per_batch=1,mode_temperature=.02,proxy_mass_weight=.1,proxy_stages=[{'fraction':0.,'gamma':.1,'frequency_count':601},{'fraction':.6,'gamma':.05,'frequency_count':1201}])
                plan.update(experimental)
                if restore:plan['restore_database']=str(Path(restore).resolve())
                from instrumentation import timing_events
                with timing_events(root/'computation_events.jsonl') if cfg['run'].get('record_computation_events',True) else nullcontext():
                    trial=ExperimentTrial(plan,base,case,problem.n_points,solver['embedding']['dimensions'],seed,root/'trial',Path(master),solver['distance']['type'])
                    result=trial.run()
                result['restored_evaluations']=getattr(trial,'restored_evaluations',0)
                result['computed_true_evaluations']-=result['restored_evaluations']
                write_json(root/'trial/results.json',result)
                internal=json.loads((root/'trial/config.json').read_text());write_json(root/'resolved_config.json',internal)
                write_json(root/'trial/config.json',cfg)
                from plotting import plot_trial
                if (root/'trial/best.npz').exists():plot_trial(root/'trial')
            fine_count=cfg['run'].get('fine_frequency_count')
            if fine_count and positions is not None and (root/'trial/best.npz').exists():
                fine_cfg=deepcopy(cfg['problem']);fine_cfg.pop('frequencies',None);fine_cfg['frequency_range']=[problem.frequencies[0],problem.frequencies[-1]];fine_cfg['frequency_resolution']=fine_count
                fine=PlasmonProblem.from_config(fine_cfg)
                with np.load(root/'trial/best.npz') as best:best_positions=best['positions']
                t=time.perf_counter();ft=fine.spectrum(positions);fs=fine.spectrum(best_positions);fine.target_spectrum=tuple(ft)
                write_json(root/'fine_check.json',dict(metrics=fine.score_spectrum(fs),seconds=time.perf_counter()-t,selection='analysis only'))
                np.savez_compressed(root/'fine_check.npz',frequencies=fine.frequencies,target_spectrum=ft,best_spectrum=fs)
            state.update(status=result['status'],evaluations=result.get('budgeted_evaluations',result.get('objective_evaluations')),best_objective=result['best_objective'],objective_metrics=result['objective_metrics'])
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise
    finally:
        state.update(finished_utc=now(),wall_seconds=time.perf_counter()-started);write_json(root/'run.json',state)
    return state

def run_staged(cfg,problem,positions,target,seed,root):
    from staged_reconstruction import solve,InverseSettings
    settings=dict(cfg['solver'].get('settings',{}));settings['max_iterations']=cfg['run']['iteration_budget']
    from instrumentation import timing_events
    with timing_events(root/'computation_events.jsonl') if cfg['run'].get('record_computation_events',True) else nullcontext():
        outcome=solve(problem,settings=InverseSettings(**settings),seed=seed)
    folder=root/'trial';folder.mkdir()
    clock=time.perf_counter();spectrum=problem.spectrum(outcome.best_candidate);metrics=problem.score_spectrum(spectrum)
    termination=outcome.diagnostics['result']['status']
    result=dict(status='failed' if termination=='numerical_failure' else 'complete',termination=termination,method='staged_reconstruction',seed=seed,n_points=problem.n_points,best_objective=outcome.best_objective,objective_metrics=metrics,objective_evaluations=outcome.evaluations,iteration_budget=cfg['run']['iteration_budget'],diagnostics=outcome.diagnostics,verification_seconds=time.perf_counter()-clock,accounting='Iteration-limited MSE solver; forward calls counted separately; reverse-stage work is additional.')
    np.testing.assert_allclose(metrics['objective'],outcome.best_objective,rtol=1e-9,atol=1e-12)
    write_json(folder/'results.json',result);write_json(folder/'config.json',cfg)
    np.savez_compressed(folder/'best.npz',positions=outcome.best_candidate.reshape(problem.n_dimensions,problem.n_points),frequencies=problem.frequencies,spectrum=spectrum,target_spectrum=target,target_positions=positions if positions is not None else np.empty((problem.n_dimensions,0)))
    from plotting import plot_trial
    plot_trial(folder)
    return result

def run(config,output=None,resume=None):
    from artifacts import run_lock
    root=Path(resume or output or ('outputs/run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])).resolve()
    if resume and output:raise ValueError('Resume uses its existing output directory; omit --output')
    with run_lock(root):
        return _run(config,None if resume else root,resume)


def _run(config,output=None,resume=None):
    cfg=validate(load(config) if isinstance(config,(str,Path)) else config)
    root=Path(output or ('outputs/run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])).resolve()
    if resume and output:raise ValueError('Resume uses its existing output directory; omit --output')
    if resume:
        root=Path(resume).resolve()
        if (root/'STOP').exists():raise ValueError('Remove STOP to explicitly resume this run')
        if load(root/'config.json')!=cfg:raise ValueError('Resume config differs from the saved config')
        from artifacts import provenance
        saved_provenance=load(root/'provenance.json');current_provenance=provenance()
        if any(saved_provenance[k]!=current_provenance[k] for k in ('numpy','torch')):raise ValueError('Numerical library versions changed since this run')
        if saved_provenance['source_sha256']!=current_provenance['source_sha256']:raise ValueError('Source files changed since this run; resume rejected')
    else:
        root.mkdir(parents=True,exist_ok=False);write_json(root/'config.json',cfg);source_snapshot(root)
    jobs=[]
    for seed in cfg['run']['seeds']:
        folder=root/f'seed_{seed}';restore=None
        if folder.exists():
            state=load(folder/'run.json')
            if state['status'] in ('complete','search_exhausted'):continue
            attempt=root/'attempts'/f'seed_{seed}_{time.time_ns()}';attempt.parent.mkdir(exist_ok=True);folder.rename(attempt)
            if (attempt/'trial/evaluations.sqlite3').exists():restore=attempt/'trial/evaluations.sqlite3'
        jobs.append((cfg,seed,str(folder),str(root),str(restore) if restore else None))
    state=dict(status='running',started_utc=now(),seeds=cfg['run']['seeds']);write_json(root/'run.json',state)
    try:
        if cfg['run']['workers']==1:
            for args in jobs:run_case(*args)
        else:
            with ProcessPoolExecutor(max_workers=cfg['run']['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
                futures=[pool.submit(run_case,*args) for args in jobs]
                for future in futures:future.result()
        records=[load(root/f'seed_{s}/run.json') for s in cfg['run']['seeds']]
        state.update(status='complete' if all(r['status'] in ('complete','search_exhausted') for r in records) else 'partial',runs=records)
    except BaseException as error:
        state.update(status='failed',error=str(error));raise
    finally:state['finished_utc']=now();write_json(root/'run.json',state)
    return root

def sweep(config,output):
    """Matrix sweeps and held-out confirmation use the ordinary run function."""
    import re
    cfg=load(config);base=cfg['base']
    if isinstance(base,str):base=load(Path(config).parent/base)
    variants=cfg.get('variants',[{'name':'base','overrides':{}}]);matrix=cfg.get('matrix',{})
    names=[v['name'] for v in variants]
    if len(set(names))!=len(names) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',name) for name in names):
        raise ValueError('Variant names must be unique safe directory names')
    if any(not isinstance(v,list) or not v for v in matrix.values()):raise ValueError('Matrix axes must be nonempty lists')
    confirmation=cfg.get('confirmation')
    screening=cfg.get('screening')
    if confirmation and not screening:raise ValueError('Confirmation needs a screening stage')
    if confirmation and set(screening['seeds']) & set(confirmation['seeds']):raise ValueError('Confirmation seeds must be held out')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);write_json(output/'sweep.json',cfg);source_snapshot(output)
    started=time.perf_counter();deadline=started+cfg.get('wall_time_limit_seconds',float('inf'))
    state=dict(status='running',started_utc=now(),cases=[])
    def stage(variants,settings,label):
        records=[]
        for variant in variants:
            for index,values in enumerate(itertools.product(*matrix.values())):
                case=merged(base,variant.get('overrides',{}))
                for dotted,value in zip(matrix,values):
                    node=case;parts=dotted.split('.')
                    for part in parts[:-1]:node=node.setdefault(part,{})
                    node[parts[-1]]=value
                if settings:case['run']=merged(case['run'],{k:v for k,v in settings.items() if k in ('seeds','evaluation_budget')})
                if (output/'STOP').exists():raise KeyboardInterrupt('Sweep STOP requested')
                remaining=deadline-time.perf_counter()
                if remaining<=0:raise TimeoutError('Sweep wall safety cap reached')
                case['run']['wall_time_limit_seconds']=min(case['run']['wall_time_limit_seconds'],remaining/max(1,len(case['run']['seeds'])))
                name=f"{label}_{variant['name']}_{index:03d}"
                directory=run(case,output/name)
                saved=load(directory/'run.json')
                record=dict(name=name,variant=variant['name'],stage=label,status=saved['status'],runs=saved['runs'])
                records.append(record);state['cases'].append(record);write_json(output/'sweep_run.json',state)
        return records
    try:
        records=stage(variants,screening,'screening' if screening else 'run')
        if confirmation:
            scores={v['name']:[] for v in variants}
            valid={v['name']:True for v in variants}
            for record in records:
                if record['status']!='complete':valid[record['variant']]=False
                scores[record['variant']].extend(r['best_objective'] for r in record['runs'] if r['best_objective'] is not None)
            ranked=sorted((name for name in scores if scores[name] and valid[name]),key=lambda name:(float(np.mean(scores[name])),name))
            baseline=cfg.get('baseline','baseline')
            selected=([baseline] if baseline in ranked else [])+[name for name in ranked if name!=baseline][:confirmation.get('challengers',2)]
            write_json(output/'selection.json',dict(selected=selected,criterion='Mean configured objective across complete screening cases; analysis metrics excluded',mean_objectives={name:float(np.mean(scores[name])) for name in ranked}))
            stage([v for v in variants if v['name'] in selected],confirmation,'confirmation')
        state['status']='complete' if all(c['status']=='complete' for c in state['cases']) else 'partial'
    except TimeoutError as error:state.update(status='wall_cap_reached',error=str(error))
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise
    finally:
        state.update(finished_utc=now(),wall_seconds=time.perf_counter()-started);write_json(output/'sweep_run.json',state)
    return output


def forward_run(config,output):
    """Forward-only runs also save their input, source and time measurements."""
    from instrumentation import timing_events
    cfg=load(config)
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'config.json',cfg);source_snapshot(root)
    started=time.perf_counter();state=dict(status='running',started_utc=now())
    try:
        with timing_events(root/'computation_events.jsonl'):
            if 'problem' in cfg:
                torch.set_num_threads(cfg.get('run',{}).get('threads',1))
                problem,positions,spectrum=make_target(cfg);frequencies=problem.frequencies
                if positions is None:raise ValueError('A forward run requires target_positions or target_seed')
            else:
                from forward import generate_random_positions,generate_frequencies,forward_pass,result_to_dict
                positions=cfg.get('positions')
                if positions is None:
                    positions=generate_random_positions(cfg['n_points'],n_dimensions=cfg.get('n_dimensions',2),bounds=cfg.get('bounds'),random_seed=cfg.get('random_seed'))
                frequencies=cfg.get('frequencies')
                if frequencies is None:frequencies=generate_frequencies(cfg['frequency_range'],cfg['frequency_resolution'])
                result=forward_pass(positions,frequencies,**{k:cfg[k] for k in ('q','electron_charge','epsilon_b','u0','gamma','fermi_level','boltzmann_constant','temperature')})
                spectrum=np.array([row.first_eels for row in result.frequency_results]);positions=result.positions.numpy()
                write_json(root/'forward_result.json',result_to_dict(result))
        np.savez_compressed(root/'spectrum.npz',positions=positions,frequencies=frequencies,spectrum=spectrum)
        state['status']='complete'
    except BaseException as error:
        state.update(status='failed',error=str(error));raise
    finally:
        state.update(finished_utc=now(),wall_seconds=time.perf_counter()-started);write_json(root/'run.json',state)
    return root
