"""Generate one forward-only target preview and wait for explicit user approval.

This script never launches an optimizer. Each candidate has a saved target,
proposed optimization config, timing record and approval state.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np

from artifacts import write_json
from configuration import load, validate
from execution import forward_run
from problem import PlasmonProblem


def preview(base_config, seed, output):
    output = Path(output).resolve()
    cfg = load(base_config)
    problem = PlasmonProblem.from_config(cfg['problem'])
    positions = problem.coordinates(problem.sample(seed)).numpy()
    for field in ('target_positions', 'target_seed', 'target_spectrum'):
        cfg.pop(field, None)
    cfg['target_positions'] = positions.tolist()
    cfg = validate(cfg)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output/'optimization_config.json'
    write_json(config_path, cfg)
    forward = forward_run(config_path, output/'forward')
    with np.load(forward/'spectrum.npz') as data:
        frequencies = data['frequencies'].copy()
        spectrum = data['spectrum'].copy()
    problem.target_spectrum = tuple(spectrum)
    metrics = problem.score_spectrum(spectrum)
    state = dict(status='awaiting_user_approval', optimization_started=False,
                 approval_required='Explicit yes for this target before optimization',
                 target_sampling_seed=seed, n_points=problem.n_points,
                 frequency_range=[float(frequencies[0]), float(frequencies[-1])],
                 frequency_count=len(frequencies), target_peak_count=metrics['target_peak_count'],
                 target_peaks=metrics['target_peaks'],
                 forward_wall_seconds=load(forward/'run.json')['wall_seconds'],
                 optimization_config=str(config_path),
                 planned_optimization=dict(method=cfg['solver']['type'],
                     distance=cfg['solver']['distance'],
                     embedding_dimensions=cfg['solver']['embedding']['dimensions'],
                     pool_size=cfg['solver']['pool_size'],
                     num_starts=cfg['solver']['search']['num_starts'],
                     round_evaluation_budget=cfg['solver']['search']['round_evaluation_budget'],
                     seeds=cfg['run']['seeds'], evaluation_budget=cfg['run']['evaluation_budget']))
    write_json(output/'review.json', state)
    from study.presentation import style, BLUE, ORANGE, positions_axis, spectrum_axis, save
    import matplotlib.pyplot as plt
    style()
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.4),
                               gridspec_kw={'width_ratios': [1, 1.7]}, layout='constrained')
    positions_axis(axes[0], problem.bounds, problem.grid_spacing)
    axes[0].scatter(*positions, color=BLUE, s=58, zorder=3)
    axes[1].plot(frequencies, spectrum, color=ORANGE, linewidth=2)
    spectrum_axis(axes[1], frequencies)
    save(figure, output, 'preview')
    print(json.dumps(state, indent=2))
    return output


def preview_batch(base_config, seed, output, count=5, min_peaks=3, first_id=3, max_attempts=500):
    """Screen one candidate at a time, retaining only eligible forward previews."""
    if count<1 or min_peaks<1 or max_attempts<count:
        raise ValueError('Positive count/peak threshold and enough attempts are required')
    from instrumentation import timing_events
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    cfg=load(base_config);problem=PlasmonProblem.from_config(cfg['problem'])
    import torch
    torch.set_num_threads(cfg['run'].get('threads',1))
    started=time.perf_counter();selected=[];records=[];spectra=[];layouts=[]
    state=dict(status='screening',optimization_started=False,
               requested_layouts=count,minimum_interior_peaks=min_peaks,
               peak_rule=cfg['problem']['objective'],selected=[])
    write_json(output/'review.json',state)
    with timing_events(output/'screening_events.jsonl'),(output/'screening.jsonl').open('x') as log:
        for attempt in range(max_attempts):
            candidate_seed=seed+attempt
            positions=problem.coordinates(problem.sample(candidate_seed)).numpy()
            tick=time.perf_counter();spectrum=problem.spectrum(positions)
            problem.target_spectrum=tuple(spectrum);metrics=problem.score_spectrum(spectrum)
            interior=sum(not peak['endpoint'] for peak in metrics['target_peaks'])
            record=dict(seed=candidate_seed,peak_count=metrics['target_peak_count'],
                        interior_peak_count=interior,seconds=time.perf_counter()-tick,
                        accepted=interior>=min_peaks)
            records.append(record);spectra.append(spectrum);layouts.append(positions)
            log.write(json.dumps(record)+'\n');log.flush()
            if record['accepted']:
                identifier=first_id+len(selected)
                directory=preview(base_config,candidate_seed,output/f'target_{identifier:03d}')
                review=load(directory/'review.json')
                assert review['target_peak_count']>=min_peaks
                assert not review['optimization_started']
                selected.append(dict(target_id=identifier,directory=str(directory),
                                     seed=candidate_seed,peak_count=review['target_peak_count'],
                                     frequencies=[p['frequency'] for p in review['target_peaks']]))
                if len(selected)==count:break
    np.savez_compressed(output/'screening_data.npz',positions=np.array(layouts),
                        spectra=np.array(spectra),frequencies=problem.frequencies,
                        seeds=np.array([r['seed'] for r in records]))
    state.update(status='awaiting_user_approval' if len(selected)==count else 'screening_limit_reached',
                 selected=selected,screened_layouts=len(records),seconds=time.perf_counter()-started)
    write_json(output/'review.json',state)
    if len(selected)!=count:
        raise RuntimeError(f'Only {len(selected)} qualifying layouts after {max_attempts} attempts')
    from study.presentation import style, BLUE, ORANGE, positions_axis, spectrum_axis, legend, save
    import matplotlib.pyplot as plt
    style()
    figure,axes=plt.subplots(count,2,figsize=(11.6,3.8*count),squeeze=False,
                            gridspec_kw={'width_ratios':[1,1.8]},layout='constrained')
    for row,item in enumerate(selected):
        with np.load(Path(item['directory'])/'forward/spectrum.npz') as data:
            left,right=axes[row]
            positions_axis(left,problem.bounds,problem.grid_spacing)
            left.scatter(*data['positions'],color=BLUE,s=48,zorder=3,label=f"Target {item['target_id']}")
            legend(left,loc='lower left',bbox_to_anchor=(0,1.01),borderaxespad=0)
            right.plot(data['frequencies'],data['spectrum'],color=ORANGE,linewidth=1.8,
                       label=f"{item['peak_count']} peaks")
            spectrum_axis(right,data['frequencies']);legend(right,loc='upper left')
    save(figure,output,'five_targets')
    print(json.dumps(state,indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--min-peaks',type=int,default=3)
    parser.add_argument('--first-id',type=int,default=3)
    args = parser.parse_args()
    if args.count==1:preview(args.base_config,args.seed,args.output)
    else:preview_batch(args.base_config,args.seed,args.output,args.count,args.min_peaks,args.first_id)


if __name__ == '__main__':
    main()
