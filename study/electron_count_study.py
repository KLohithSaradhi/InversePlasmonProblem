"""Memory-bounded FirstEELS visualization across particle counts.

The real Hamiltonian permits pairing transitions i,j and j,i. All nonzero
finite-temperature transitions are included; this is not a binned response.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np
import torch
from forward import interaction_matrices,_fermi_function,eels
from problem import PlasmonProblem


def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def nested_layouts(counts,*,bounds=(1.,1.),spacing=.025,seed=123):
    counts=list(counts)
    if not counts or any(type(n) is not int or n<1 for n in counts):raise ValueError('Counts must be positive integers')
    if not math.isfinite(spacing) or spacing<=0:raise ValueError('Spacing must be positive')
    shape=tuple(math.floor(math.nextafter(b/spacing,math.inf))+1 for b in bounds)
    if max(counts)>math.prod(shape):raise ValueError('Grid cannot hold the largest requested layout')
    ids=np.random.default_rng(seed).choice(math.prod(shape),max(counts),replace=False)
    positions=np.array(np.unravel_index(ids,shape),dtype=float)*spacing
    return {n:positions[:,:n].copy() for n in counts}


from paired_response import PairedResponse


@contextmanager
def execution(threads):
    previous=torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        yield
    finally:
        torch.set_num_threads(previous)


def frequencies_for(config,n):
    count=config.get('frequency_counts',{}).get(str(n),config['frequency_count'])
    return np.linspace(*config['frequency_range'],count,dtype=float)


def fingerprint(config,n,positions,frequencies):
    import forward
    payload={'n':n,'physical':config['physical'],'positions':positions.tolist(),'frequencies':frequencies.tolist(),
             'block_size':config['pair_block_size'],'cache_bytes':config['pair_cache_bytes'],
             'threads':config['threads_large'] if n>100 else config['threads_small'],
             'torch':torch.__version__,'numpy':np.__version__,
             'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'forward_sha256':hashlib.sha256(Path(forward.__file__).read_bytes()).hexdigest(),
             'paired_sha256':hashlib.sha256(Path(__import__('paired_response').__file__).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def save_arrays(path,frequencies,spectrum,positions):
    temporary=path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(temporary,frequencies=frequencies,spectrum=spectrum,positions=positions)
    temporary.replace(path)


def run_case(config,n,positions,output):
    output=Path(output);folder=output/f'N_{n}';folder.mkdir(parents=True,exist_ok=True)
    frequencies=frequencies_for(config,n);identity=fingerprint(config,n,positions,frequencies)
    meta_path=folder/'metadata.json';arrays_path=folder/'spectrum.npz';events_path=folder/'frequencies.jsonl'
    meta=json.loads(meta_path.read_text()) if meta_path.exists() else {'n_electrons':n,'fingerprint':identity,'setup_attempts':[]}
    if meta['fingerprint']!=identity:raise ValueError(f'N={n} cache inputs/code differ; choose a new output directory')
    if meta.get('status')=='complete' and arrays_path.exists():
        print(f'N={n}: loaded completed cache ({meta["forward_compute_seconds"]:.3f} s forward)',flush=True)
        return meta
    spectrum=np.full(len(frequencies),np.nan);times={}
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            try:row=json.loads(line)
            except ValueError:continue
            i=row['index']
            if frequencies[i]!=row['frequency']:raise ValueError('Cached frequency differs')
            spectrum[i]=row['first_eels'];times[i]=row
    threads=config['threads_large'] if n>100 else config['threads_small']
    meta.update(status='running',started_utc=datetime.now(timezone.utc).isoformat(),frequency_count=len(frequencies),
                frequencies_completed=int(np.isfinite(spectrum).sum()),threads=threads,positions=positions.tolist(),
                physical=config['physical'],method='all nonzero paired finite-temperature transitions; general dielectric eigenvalues',
                device='cpu',precision='float64/complex128')
    write_json(meta_path,meta);clock=time.perf_counter()
    try:
        with execution(threads),torch.no_grad():
            start=time.perf_counter();prepared=PairedResponse(positions,config['physical'],block_size=config['pair_block_size'],cache_bytes=config['pair_cache_bytes'])
            meta['setup_attempts'].append(time.perf_counter()-start);meta['active_transition_pairs']=len(prepared.ii)
            meta['pair_density_cache_bytes']=prepared.densities.numel()*8 if prepared.densities is not None else 0
            write_json(meta_path,meta)
            with events_path.open('a') as stream:
                for i,omega in enumerate(frequencies):
                    if math.isfinite(spectrum[i]):continue
                    start=time.perf_counter();value,chi_seconds,eig_seconds=prepared.first_eels(float(omega));seconds=time.perf_counter()-start
                    spectrum[i]=value
                    row={'index':i,'frequency':float(omega),'first_eels':value,'response_seconds':chi_seconds,
                         'dielectric_seconds':eig_seconds,'frequency_seconds':seconds,'utc':datetime.now(timezone.utc).isoformat()}
                    times[i]=row;stream.write(json.dumps(row)+'\n');stream.flush()
                    if (i+1)%config['save_every']==0 or i+1==len(frequencies):
                        meta['frequencies_completed']=int(np.isfinite(spectrum).sum());meta['wall_seconds_this_attempt']=time.perf_counter()-clock
                        write_json(meta_path,meta);save_arrays(arrays_path,frequencies,spectrum,positions)
                        print(f'N={n}: {i+1}/{len(frequencies)} frequencies; {meta["wall_seconds_this_attempt"]:.1f} s wall',flush=True)
        meta.update(status='complete',forward_compute_seconds=sum(meta['setup_attempts'])+sum(row['frequency_seconds'] for row in times.values()),
                    response_seconds=sum(row['response_seconds'] for row in times.values()),dielectric_seconds=sum(row['dielectric_seconds'] for row in times.values()),
                    frequencies_completed=len(frequencies),wall_seconds_this_attempt=time.perf_counter()-clock,finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        meta.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error),
                    frequencies_completed=int(np.isfinite(spectrum).sum()),wall_seconds_this_attempt=time.perf_counter()-clock)
        raise
    finally:
        save_arrays(arrays_path,frequencies,spectrum,positions);write_json(meta_path,meta)
    return meta


def timing_rows(config,output):
    rows=[]
    for n in config['counts']:
        path=Path(output)/f'N_{n}/metadata.json'
        m=json.loads(path.read_text()) if path.exists() else {}
        rows.append({'electrons':n,'status':m.get('status','disabled' if n not in config['enabled_counts'] else 'not_run'),
                     'frequencies':m.get('frequency_count',len(frequencies_for(config,n))),
                     **{k:m.get(k) for k in ('forward_compute_seconds','response_seconds','dielectric_seconds','wall_seconds_this_attempt','threads','frequencies_completed')}})
    return rows


def write_timings(config,output):
    rows=timing_rows(config,output)
    with (Path(output)/'timings.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


def plot_comparison(config,output,*,save=True):
    import matplotlib.pyplot as plt
    layouts=nested_layouts(config['counts'],bounds=config['bounds'],spacing=config['grid_spacing'],seed=config['seed'])
    fig,axes=plt.subplots(len(config['counts']),2,figsize=(15,3.2*len(config['counts'])),
                          gridspec_kw={'width_ratios':[1,2.7]},layout='constrained')
    data={}
    for n in config['counts']:
        path=Path(output)/f'N_{n}/spectrum.npz'
        if path.exists():
            with np.load(path) as a:data[n]=(a['frequencies'].copy(),a['spectrum'].copy())
    maximum=max((np.nanmax(y) for _,y in data.values() if np.isfinite(y).any()),default=1)
    for row,n in enumerate(config['counts']):
        layout,axis=axes[row];xy=layouts[n]
        layout.scatter(xy[0],xy[1],s=25 if n<=100 else 5,c='#264653',linewidths=0)
        layout.set(xlim=(-.025,config['bounds'][0]+.025),ylim=(-.025,config['bounds'][1]+.025),aspect='equal',
                   xlabel='x',ylabel='y',title=f'{n:,} electrons');layout.grid(alpha=.12)
        axis.set(xlim=config['frequency_range'],ylim=(0,maximum*1.05),xlabel='Frequency',ylabel='FirstEELS')
        axis.grid(alpha=.18)
        if n in data:
            f,y=data[n];axis.plot(f,y,color='#d95f02',lw=.8)
            meta=json.loads((Path(output)/f'N_{n}/metadata.json').read_text())
            axis.set_title(f"{len(f):,} frequencies | forward {meta.get('forward_compute_seconds',float('nan')):.3f} s | {meta['status']}")
        else:
            axis.text(.5,.52,'Spectrum not computed\n1,000-electron execution is off by default' if n==1000 else 'Spectrum not computed',
                      ha='center',va='center',transform=axis.transAxes,color='#666666',fontsize=12)
    fig.suptitle('Electron layouts and forward FirstEELS spectra\nNested random layouts; common box, grid and physics; common intensity scale',fontsize=15)
    if save:
        fig.savefig(Path(output)/'layouts_and_spectra.png',dpi=150);fig.savefig(Path(output)/'layouts_and_spectra.pdf')
    return fig


def run_study(config,output,*,counts=None):
    import forward
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    layouts=nested_layouts(config['counts'],bounds=config['bounds'],spacing=config['grid_spacing'],seed=config['seed'])
    registered=output/'config.json'
    if registered.exists():
        previous=json.loads(registered.read_text())
        for key in ('counts','bounds','grid_spacing','seed','physical','frequency_range'):
            if config[key]!=previous[key]:raise ValueError('Study geometry/physics changed; choose a new output directory')
    else:write_json(registered,config)
    write_json(output/'active_config.json',config)
    source=output/'source';source.mkdir(exist_ok=True)
    for p in (Path(__file__),Path(forward.__file__)):
        target=source/p.name
        if target.exists() and target.read_bytes()!=p.read_bytes():raise ValueError('Cached study source differs; choose a new output directory')
        target.write_bytes(p.read_bytes())
    write_json(output/'provenance.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'platform':platform.platform(),'scope':'One forward spectrum per selected particle count; not optimization',
        'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'forward_sha256':hashlib.sha256(Path(forward.__file__).read_bytes()).hexdigest()})
    selected=config['enabled_counts'] if counts is None else counts
    for n in selected:
        if n not in layouts:raise ValueError(f'Unregistered electron count {n}')
        problem=PlasmonProblem(n,2,tuple(config['bounds']),(float(config['frequency_range'][0]),),config['physical'],grid_spacing=config['grid_spacing'])
        problem.coordinates(layouts[n])
        run_case(config,n,layouts[n],output);write_timings(config,output)
    return write_timings(config,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('runs/electron_count_visualisation.json'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--counts',nargs='+',type=int)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    run_study(config,args.output,counts=args.counts)
    import matplotlib.pyplot as plt
    figure=plot_comparison(config,args.output);plt.close(figure)
    print(args.output.resolve())


if __name__=='__main__':main()
