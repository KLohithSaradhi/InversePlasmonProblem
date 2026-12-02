"""Find noncongruent continuous 2D layouts with nearly identical band spectra.

This is a bounded presentation study, not a discrete FastMap run. The existing
q=1 differentiable evaluator is used with its exact modal maximum. Every final
comparison is verified through the shared paired forward backend.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
import torch

from artifacts import write_json, source_snapshot
from gradient_moves import hamiltonian, spectrum_from_h
from problem import PlasmonProblem

ROOT = Path(__file__).resolve().parents[1]


def geometry_comparison(first, second):
    """Distance invariants plus a multistart rigid alignment (reflection allowed)."""
    first, second = np.asarray(first), np.asarray(second)
    a, b = first.T-first.T.mean(0), second.T-second.T.mean(0)
    da = np.linalg.norm(a[:, None]-a[None, :], axis=-1)
    db = np.linalg.norm(b[:, None]-b[None, :], axis=-1)
    pairs = np.triu_indices(len(a), 1)
    # Unequal distance multisets rigorously exclude congruence under any labels.
    distances_rmse = float(np.sqrt(np.mean((np.sort(da[pairs])-np.sort(db[pairs]))**2)))
    best = float('inf')
    for reflect in (-1, 1):
        for angle in np.linspace(0, 2*np.pi, 72, endpoint=False):
            q = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ np.diag([1, reflect])
            for _ in range(30):
                rows, cols = linear_sum_assignment(((a[:, None]-(b@q)[None, :])**2).sum(-1))
                left, right = np.linalg.svd(b[cols].T@a[rows])[:3:2]
                updated = left@right
                if np.max(abs(q-updated)) < 1e-12:break
                q = updated
            error = float(np.sqrt(np.mean(((a[rows]-b[cols]@q)**2).sum(-1))))
            best = min(best, error)
    return dict(pair_distance_multiset_rmse=distances_rmse,
                best_alignment_rmsd=best,
                alignment='72 starts per reflection; alternating assignment and rigid Procrustes, upper bound on optimal RMSD',
                noncongruent=distances_rmse>1e-6)


def fit(example, output, seconds=180, iterations=300):
    output = Path(output);output.mkdir(parents=True, exist_ok=False)
    source_snapshot(output)
    cfg = json.loads((Path(example)/'config.json').read_text())
    cfg['problem']['grid_spacing'] = None
    cfg['problem']['spectrum_backend'] = 'paired'
    physical = cfg['problem']['physical']
    with np.load(Path(example)/'data.npz') as data:
        target = data['target_positions'].copy()
        seed = data['positions'].copy()
    torch.set_num_threads(1)
    started = time.perf_counter();deadline = started+seconds
    positions = seed.copy();events = (output/'fit.jsonl').open('x')
    history=[];calls=0
    write_json(output/'config.json',dict(problem=cfg['problem'],target_positions=target.tolist(),initial_positions=seed.tolist(),seconds=seconds,max_iterations_per_stage=iterations,stages=[.05,.02,.01]))
    try:
        for stage,gamma,count in [(0,.05,301),(1,.02,501),(2,.01,1001)]:
            frequencies=np.linspace(*cfg['problem']['frequency_range'],count)
            with torch.no_grad():
                goal=spectrum_from_h(hamiltonian(target,physical),frequencies,physical,gamma=gamma,mode_temperature=0)
            scale=float(goal.square().mean())
            best={'value':float('inf'),'positions':positions.copy()}
            def objective(raw):
                nonlocal calls
                if time.perf_counter()>=deadline:raise TimeoutError('Study time limit')
                tick=time.perf_counter()
                candidate=raw.reshape(2,-1)
                d2=((candidate.T[:,None]-candidate.T[None,:])**2).sum(-1)
                if d2[np.triu_indices(candidate.shape[1],1)].min()<1e-10:
                    displacement=raw-seed.reshape(-1)
                    return 1e6+float(displacement@displacement),2*displacement
                p=torch.tensor(candidate,dtype=torch.float64,requires_grad=True)
                spectrum=spectrum_from_h(hamiltonian(p,physical),frequencies,physical,gamma=gamma,mode_temperature=0)
                spectral=(spectrum-goal).square().mean()/scale
                pair_distances=torch.pdist(p.T)
                barrier=100*torch.relu(.025-pair_distances).square().sum()
                loss=spectral+barrier
                loss.backward();value=float(loss.detach());gradient=p.grad.detach().numpy().reshape(-1)
                if not np.isfinite(value) or not np.isfinite(gradient).all():raise FloatingPointError('Nonfinite objective/gradient')
                calls+=1
                if value<best['value']:best.update(value=value,positions=p.detach().numpy().copy())
                record=dict(call=calls,stage=stage,gamma=gamma,frequency_count=count,normalized_spectrum_mse=float(spectral.detach()),barrier=float(barrier.detach()),elapsed_seconds=time.perf_counter()-started,computation_seconds=time.perf_counter()-tick)
                history.append(record);events.write(json.dumps(record)+'\n');events.flush()
                if calls%25==0:print(json.dumps(record),flush=True)
                return value,gradient
            try:
                result=minimize(objective,positions.reshape(-1),method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*positions.size,options=dict(maxiter=iterations,maxls=30,ftol=1e-14,gtol=1e-9,maxcor=20))
                termination=str(result.message)
            except TimeoutError:
                termination='time_limit'
            positions=best['positions']
            np.savez_compressed(output/f'stage_{stage}.npz',positions=positions,target_positions=target)
            write_json(output/f'stage_{stage}.json',dict(termination=termination,best_objective=best['value'],gamma=gamma,frequency_count=count))
            print(json.dumps(dict(stage=stage,termination=termination,best_objective=best['value'])),flush=True)
            if termination=='time_limit':break
    finally:
        events.close()
    # Fine-grid validation does not drive the search.
    problem_cfg=dict(cfg['problem']);problem_cfg['frequency_resolution']=4001
    problem_cfg.pop('frequencies',None)
    problem=PlasmonProblem.from_config(problem_cfg)
    clock=time.perf_counter();target_spectrum=problem.spectrum(target);spectrum=problem.spectrum(positions)
    problem.target_spectrum=tuple(target_spectrum);metrics=problem.score_spectrum(spectrum)
    relative=float(np.linalg.norm(spectrum-target_spectrum)/np.linalg.norm(target_spectrum))
    metadata=dict(status='complete',same_physics=True,continuous_positions=True,frequency_window=list(cfg['problem']['frequency_range']),frequency_count=len(problem.frequencies),normalized_l2_error=relative,maximum_error_fraction_of_target_peak=float(np.max(abs(spectrum-target_spectrum))/target_spectrum.max()),metrics=metrics,geometry=geometry_comparison(target,positions),fit_calls=calls,fit_seconds=history[-1]['elapsed_seconds'],verification_seconds=time.perf_counter()-clock,total_seconds=time.perf_counter()-started)
    np.savez_compressed(output/'comparison.npz',target_positions=target,positions=positions,initial_positions=seed,frequencies=problem.frequencies,target_spectrum=target_spectrum,spectrum=spectrum)
    write_json(output/'results.json',metadata)
    print(json.dumps(metadata,indent=2),flush=True)
    return output


def render_example(example, output):
    """Plot the saved pair; verify its spectra without rerunning the fit."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from study.presentation import style, BLUE, ORANGE, positions_axis, spectrum_axis, legend, save
    example, output = Path(example), Path(output)
    config = json.loads((example/'config.json').read_text())
    with np.load(example/'data.npz') as data:
        a, b = data['positions_a'], data['positions_b']
        frequencies, ya, yb = data['frequencies'], data['spectrum_a'], data['spectrum_b']
    problem = PlasmonProblem.from_config(config['problem'])
    torch.set_num_threads(1)
    np.testing.assert_allclose(problem.spectrum(a), ya, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(problem.spectrum(b), yb, rtol=2e-9, atol=2e-11)
    if not geometry_comparison(a,b)['noncongruent']:raise ValueError('Pair must have different internal geometry')
    style();output.mkdir(parents=True,exist_ok=True)
    figure = plt.figure(figsize=(14,4.2),layout='constrained')
    grid = figure.add_gridspec(1,4)
    first=figure.add_subplot(grid[0,0]);second=figure.add_subplot(grid[0,1]);spectra=figure.add_subplot(grid[0,2:])
    for axis,positions,color,label in [(first,a,BLUE,'Layout A'),(second,b,ORANGE,'Layout B')]:
        positions_axis(axis,problem.bounds,.05)
        axis.xaxis.set_minor_locator(NullLocator());axis.yaxis.set_minor_locator(NullLocator())
        axis.scatter(*positions,color=color,s=55,zorder=3,label=label)
        legend(axis,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0)
    spectra.plot(frequencies,ya,color=BLUE,linewidth=2.7,label='Layout A')
    spectra.plot(frequencies,yb,color=ORANGE,linewidth=1.7,linestyle='--',label='Layout B')
    spectrum_axis(spectra,frequencies);legend(spectra,loc='upper left')
    save(figure,output,'different_geometries_spectrum')
    print('Saved comparison to', output/'different_geometries_spectrum.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example',type=Path,default=ROOT/'study/examples/readme_run')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=180)
    parser.add_argument('--iterations',type=int,default=300)
    parser.add_argument('--plot-example',type=Path)
    args=parser.parse_args()
    if args.plot_example:render_example(args.plot_example,args.output)
    else:fit(args.example,args.output,args.seconds,args.iterations)


if __name__=='__main__':main()
