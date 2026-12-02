"""Validated JSON inputs for the script entry point."""
from copy import deepcopy
from pathlib import Path
import json,math

METHODS=('fastmap','random_search','random_hops','gradient_hops','staged_reconstruction')
def integer(value,name,minimum=1):
    if isinstance(value,bool) or not isinstance(value,int) or value<minimum:raise ValueError(f'{name} must be an integer >= {minimum}')
    return value

def load(path):
    return json.loads(Path(path).read_text())

def normalize(config):
    cfg=deepcopy(config)
    unknown=set(cfg)-{'problem','solver','run','target_positions','target_spectrum','target_seed','description'}
    if unknown:raise ValueError(f'Unknown config fields: {sorted(unknown)}')
    if sum(k in cfg for k in ['target_positions','target_spectrum','target_seed'])!=1:raise ValueError('Supply exactly one target: positions, spectrum or seed')
    if 'problem' not in cfg:raise ValueError('Missing problem section')
    if 'target_spectrum' in cfg['problem']:raise ValueError('Put target_spectrum at the config top level')
    solver=cfg.setdefault('solver',{});run=cfg.setdefault('run',{})
    if 'run' in solver:raise ValueError('Move solver.run settings to the top-level run section')
    kind=solver.setdefault('type','fastmap')
    if set(solver)-{'type','pool_size','run','embedding','search','sampling','distance','frequency','mutation','experimental','settings'}:raise ValueError(f'Unknown solver settings: {sorted(set(solver)-set(("type","pool_size","run","embedding","search","sampling","distance","frequency","mutation","experimental","settings")))}')
    if kind not in METHODS:raise ValueError(f'Unknown solver type {kind!r}; choose {METHODS}')
    allowed={'seeds','evaluation_budget','iteration_budget','wall_time_limit_seconds','workers','threads','record_embeddings','record_computation_events','warm_start_evaluations','fine_frequency_count','cache_objectives'}
    if set(run)-allowed:raise ValueError(f'Unknown run settings: {sorted(set(run)-allowed)}')
    run.setdefault('seeds',[42]);run.setdefault('workers',1);run.setdefault('threads',1);run.setdefault('wall_time_limit_seconds',None if kind=='staged_reconstruction' else 3600)
    seeds=run['seeds']
    if not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds):raise ValueError('run.seeds must be a nonempty list of distinct seeds')
    for seed in seeds:integer(seed,'seed',0)
    for name in ['workers','threads']:integer(run[name],name)
    limit=run['wall_time_limit_seconds']
    if limit is not None and (isinstance(limit,bool) or not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit<=0):raise ValueError('Wall safety cap must be finite and positive')
    for name in ['record_embeddings','record_computation_events','cache_objectives']:
        if name in run and not isinstance(run[name],bool):raise ValueError(f'{name} must be boolean')
    for name in ['warm_start_evaluations','fine_frequency_count']:
        if name in run:integer(run[name],name,0 if name=='warm_start_evaluations' else 2)
    if not run.get('cache_objectives',True):raise ValueError('Unique-layout accounting requires cached objectives')
    if kind=='staged_reconstruction':
        if limit is not None:raise ValueError('Staged reconstruction retains iteration limits; omit wall_time_limit_seconds')
        if set(solver)-{'type','settings'}:raise ValueError('Staged solver accepts only type and settings')
        if 'evaluation_budget' in run:raise ValueError('Staged reconstruction uses run.iteration_budget, not evaluation_budget')
        integer(run.get('iteration_budget'),'iteration_budget')
        if cfg['problem'].get('objective',{}).get('type','mse')!='mse':raise ValueError('The staged solver retains its MSE objective')
        if cfg['problem'].get('grid_spacing') is not None:raise ValueError('The staged solver requires continuous coordinates (grid_spacing=null)')
    else:
        if limit is None:raise ValueError('Provide a positive wall safety cap for search')
        if 'iteration_budget' in run:raise ValueError('Only staged reconstruction accepts iteration_budget')
        integer(run.get('evaluation_budget'),'evaluation_budget')
        solver.setdefault('embedding',{}).setdefault('dimensions',3)
        solver.setdefault('distance',{'type':'susceptibility'})
        solver.setdefault('search',{}).setdefault('round_evaluation_budget',20)
        solver['search'].setdefault('num_starts',4)
        solver['search'].setdefault('embedding_mode','refit')
        solver['search'].setdefault('pool_update','retain_elites')
        solver.setdefault('sampling',{})
        if kind!='random_search' and cfg['problem'].get('grid_spacing') is None:raise ValueError('FastMap and hop methods require a discrete grid')
        if kind in ('random_hops','gradient_hops') and cfg['problem'].get('n_dimensions',2)!=2:raise ValueError('The hop prototype supports two-dimensional layouts')
        if kind in ('random_hops','gradient_hops') and run.get('warm_start_evaluations',4)<1:raise ValueError('Hop methods need at least one warm-start evaluation')
        if kind=='gradient_hops' and 'target_spectrum' in cfg:raise ValueError('Gradient prototype requires target positions to build its Hamiltonian proxy')
    return cfg


def validate(config):
    """Validate physical and solver settings without spectra or candidate pools."""
    cfg=normalize(config)
    from problem import PlasmonProblem
    problem=PlasmonProblem.from_config(cfg['problem'])
    solver=cfg['solver']
    if solver['type']=='staged_reconstruction':
        from staged_reconstruction import InverseSettings
        settings=dict(solver.get('settings',{}))
        if 'max_iterations' in settings:raise ValueError('Use run.iteration_budget for the staged iteration limit')
        InverseSettings(max_iterations=cfg['run']['iteration_budget'],**settings)
    elif solver['type']!='random_search':
        from fastmap import build_config,HierarchicalLocalSearchConfig
        from mutations import GridSamplingConfig
        from distances import make_distance
        build_config(dict(optimizer='hierarchical_local_search',run=dict(seed=cfg['run']['seeds'][0],evaluation_budget=cfg['run']['evaluation_budget'],cache_objectives=True),search=solver['search'],embedding=solver['embedding']),HierarchicalLocalSearchConfig)
        GridSamplingConfig(**solver['sampling'])
        make_distance(problem,solver['distance'],frequency=solver.get('frequency'))
    experimental=solver.get('experimental',{})
    allowed={'hops_per_batch','fastmap_exploration_per_batch','mode_temperature','proxy_mass_weight','proxy_stages'}
    if set(experimental)-allowed:raise ValueError(f'Unknown experimental controls: {sorted(set(experimental)-allowed)}')
    if solver['type'] not in ('random_hops','gradient_hops') and experimental:raise ValueError('Experimental hop controls require a hop method')
    if 'target_positions' in cfg:problem.coordinates(cfg['target_positions'])
    if 'target_spectrum' in cfg:
        import numpy as np
        target=np.asarray(cfg['target_spectrum'],dtype=float)
        if target.shape!=(len(problem.frequencies),) or not np.isfinite(target).all():raise ValueError('Target spectrum must match frequencies and be finite')
    return cfg
