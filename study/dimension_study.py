"""Distance fidelity versus nested FastMap dimensions, without spectrum sweeps."""
from __future__ import annotations
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import inspect
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
import torch
from distances import SusceptibilityDistance
from optimizer import _load_fastmap
from mutations import MixedGridSampler, GridSamplingConfig
from problem import PlasmonProblem


def pair_metrics(original, projected):
    """Unscaled energy retention and normalized raw stress on a fixed pair set.

    A Euclidean FastMap projection should contract: energy > 1 indicates
    numerical instability, not extra information. Values are never clipped.
    """
    d=np.asarray(original,dtype=float).reshape(-1);p=np.asarray(projected,dtype=float).reshape(-1)
    if d.shape!=p.shape or not len(d) or not np.isfinite(d).all() or not np.isfinite(p).all() or (d<0).any() or (p<0).any():
        raise ValueError('Expected equal, nonempty, finite nonnegative distance arrays')
    denominator=float(d@d)
    if denominator<=0:raise ValueError('Distance energy is zero')
    return {'energy_retained':float(p@p)/denominator,
            'normalized_stress':float(np.sqrt((d-p)@(d-p)/denominator)),
            'distance_expansion_fraction':float(np.mean(p>d+1e-9*max(1.,float(d.max())))),
            'pair_count':len(d)}


def neighbor_recall(original, projected, k=8, *, diagonal=False):
    d=np.array(original,dtype=float,copy=True);p=np.array(projected,dtype=float,copy=True)
    if d.shape!=p.shape or d.ndim!=2:raise ValueError('Neighbor matrices must match')
    if diagonal:
        np.fill_diagonal(d,np.inf);np.fill_diagonal(p,np.inf)
    k=min(k,d.shape[1]-int(diagonal))
    if k<1:raise ValueError('Need at least one neighbor')
    true=np.argsort(d,axis=1,kind='stable')[:,:k];pred=np.argsort(p,axis=1,kind='stable')[:,:k]
    return float(np.mean([len(set(a)&set(b))/k for a,b in zip(true,pred)]))


def features(signatures):
    s=np.asarray(signatures);return np.concatenate([s.real.reshape(len(s),-1),s.imag.reshape(len(s),-1)],axis=1)


def write_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def baseline_sites(pilot,n):
    return [tuple(json.loads((pilot/'trials'/f'N{n}_fastmap_seed{s}'/'results.json').read_text())['best_sites']) for s in [42,43,44]]


def ordering_diagnostics(sites, signatures, record):
    """Compare canonical sorting with known particle correspondence for one move."""
    rows=[];parents=len(record['parents'])
    for i,parent in enumerate(record['parent_indices']):
        if parent is None:continue
        before=sites[parent];after=sites[parents+i]
        removed=set(before)-set(after);added=set(after)-set(before)
        if len(removed)!=1 or len(added)!=1:continue
        source=next(iter(removed));destination=next(iter(added))
        labeled=[destination if s==source else s for s in before]
        permutation=[after.index(s) for s in labeled]
        canonical=float(np.linalg.norm(signatures[parent]-signatures[parents+i]))
        aligned=float(np.linalg.norm(signatures[parent]-signatures[parents+i][np.ix_(permutation,permutation)]))
        rows.append({'n_points':record['n_points'],'pool_repeat':record['repeat'],'operator':record['operators'][i],
            'parent_index':parent,'child_index':parents+i,'source':source,'destination':destination,
            'reordered_particle_rows':int(np.count_nonzero(np.asarray(permutation)!=np.arange(len(before)))),
            'canonical_distance':canonical,'particle_aligned_distance':aligned,
            'canonical_to_aligned_ratio':canonical/aligned if aligned>0 else None})
    return rows


def datasets(plan,n,metric,rng):
    total=plan['training_samples']+plan['heldout_samples'];sampler=MixedGridSampler(metric.problem,seed=int(rng.integers(2**31)))
    uniform=sampler.initial_pool(total).sites
    if len(uniform)!=total:raise ValueError('Not enough unique uniform configurations')
    cohorts=plan.get('cohorts',['uniform','visited','mutation_pool'])
    if 'uniform' in cohorts:yield 'uniform',0,uniform,[],plan['training_samples']
    if not any(c in cohorts for c in ['visited','mutation_pool']):return
    pilot=Path(plan['pilot_output']);archive=set()
    for path in sorted((pilot/'trials').glob(f'N{n}_*/evaluations.jsonl')):
        for line in path.read_text().splitlines():
            event=json.loads(line)
            if event['within_budget']:archive.add(tuple(event['sites']))
    archive=sorted(archive)
    if len(archive)<total:raise ValueError('Not enough archived configurations')
    selected=rng.choice(len(archive),total,replace=False)
    if 'visited' in cohorts:yield 'visited',0,[archive[i] for i in selected],[],plan['training_samples']
    if 'mutation_pool' not in cohorts:return
    parents=baseline_sites(pilot,n)
    for repeat in range(plan['pool_repeats']):
        sampler=MixedGridSampler(metric.problem,config=GridSamplingConfig(**plan['sampling']),seed=int(rng.integers(2**31)))
        children=sampler.children(parents,plan['pool_size']-len(parents))
        sites=parents+children.sites
        if len(sites)!=plan['pool_size']:raise ValueError('Failed to form full mixed pool')
        pair_indices=[(parent,len(parents)+i) for i,parent in enumerate(children.parent_indices) if parent is not None]
        plan['_pool_records'].append({'n_points':n,'repeat':repeat,'parents':[list(x) for x in parents],
            'operators':children.operators,'parent_indices':children.parent_indices,'diagnostics':children.diagnostics()})
        yield 'mutation_pool',repeat,sites,pair_indices,len(sites)


def project(FastMap,d,train_count,k,seed,plan):
    clock=time.perf_counter();model=FastMap(list(range(train_count)),[1]*train_count,lambda a,b:float(d[a,b]),rng=np.random.default_rng(seed))
    model.fit(k,max_iters=plan['pivot_iterations'],e=plan['threshold']);fit=time.perf_counter()-clock
    clock=time.perf_counter()
    p=np.vstack([model.P]+[model.get_coord(i)[None,:] for i in range(train_count,len(d))])
    query=time.perf_counter()-clock
    if not np.isfinite(p).all():raise FloatingPointError('Nonfinite FastMap coordinates')
    # Query projection must reproduce fitted coordinates for its training objects.
    for i in [0,train_count//2,train_count-1]:
        np.testing.assert_allclose(model.get_coord(i),p[i],rtol=1e-6,atol=1e-7)
    return p,model,fit,query


def curves(x,p,d,train_count,kmax,metadata,pairs,plan):
    rows=[];n=len(d);pairsets={'train':np.triu_indices(train_count,1)}
    if train_count<n:
        u,v=np.triu_indices(n-train_count,1);pairsets['heldout']=(u+train_count,v+train_count)
    if pairs:pairsets['parent_child']=tuple(np.asarray(pairs,dtype=int).T)
    sq=np.zeros_like(d)
    for k in range(1,kmax+1):
        clock=time.perf_counter();sq+=(p[:,k-1,None]-p[None,:,k-1])**2;reconstructed=np.sqrt(sq)
        for split,indices in pairsets.items():
            row={**metadata,'dimensions':k,'split':split,**pair_metrics(d[indices],reconstructed[indices])}
            if split=='heldout':row['neighbor_recall']=neighbor_recall(d[train_count:,:train_count],reconstructed[train_count:,:train_count],plan['neighbors'])
            elif split=='train':row['neighbor_recall']=neighbor_recall(d[:train_count,:train_count],reconstructed[:train_count,:train_count],plan['neighbors'],diagonal=True)
            row['metric_seconds']=time.perf_counter()-clock;rows.append(row)
    return rows


def aggregate(rows):
    grouped=defaultdict(list)
    for row in rows:grouped[tuple(row[k] for k in ['n_points','cohort','method','split','dimensions'])].append(row)
    result=[]
    for key,group in sorted(grouped.items()):
        row=dict(zip(['n_points','cohort','method','split','dimensions'],key));row['repeats']=len(group)
        for metric in ['energy_retained','normalized_stress','neighbor_recall','distance_expansion_fraction']:
            values=[r[metric] for r in group if metric in r]
            if values:row.update({metric+'_mean':float(np.mean(values)),metric+'_min':float(np.min(values)),metric+'_max':float(np.max(values))})
        result.append(row)
    return result


def plot(root,summary,plan):
    colors={'uniform':'#0072b2','visited':'#009e73','mutation_pool':'#d55e00'}
    for n in plan['counts']:
        fig,axes=plt.subplots(1,3,figsize=(16,4.9),layout='constrained')
        for cohort in ['uniform','visited','mutation_pool']:
            split='train' if cohort=='mutation_pool' else 'heldout'
            for method in ['FastMap','PCA']:
                rows=[r for r in summary if r['n_points']==n and r['cohort']==cohort and r['method']==method and r['split']==split]
                if not rows:continue
                x=[r['dimensions'] for r in rows];style='-' if method=='FastMap' else '--'
                label=f'{cohort.replace("_"," ")} / {method}'
                for ax,metric in zip(axes,['energy_retained','normalized_stress','neighbor_recall']):
                    y=[r[metric+'_mean'] for r in rows]
                    ax.plot(x,y,style,color=colors[cohort],label=label,lw=1.8,alpha=1 if method=='FastMap' else .65)
                    if method=='FastMap':ax.fill_between(x,[r[metric+'_min'] for r in rows],[r[metric+'_max'] for r in rows],color=colors[cohort],alpha=.12)
        for ax,title in zip(axes,['Squared-distance energy retained','Normalized distance stress (lower better)',f'Nearest-neighbor recall@{plan["neighbors"]}']):
            ax.axvline(3,color='black',ls=':',alpha=.7,label='Current k=3');ax.set(xlabel='Embedding dimensions',ylabel=title,xlim=(1,plan['max_dimensions']));ax.grid(alpha=.2)
        axes[0].axhline(.9,color='gray',ls=':',lw=.8);axes[0].axhline(.95,color='gray',ls=':',lw=.8)
        axes[0].set_ylim(0,1.03);axes[2].set_ylim(0,1.03)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=4,fontsize=9)
        fig.suptitle(f'N={n}: susceptibility Frobenius distance at omega=0.1\nGlobal curves: held-out pairs; mutation pools: refitted pairs. Bands: observed repeat ranges.')
        for ext in ['png','pdf']:fig.savefig(root/f'N{n}_dimensions.{ext}',dpi=160)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
        for split,style in [('train','-'),('parent_child','--')]:
            rows=[r for r in summary if r['n_points']==n and r['cohort']=='mutation_pool' and r['method']=='FastMap' and r['split']==split]
            for ax,metric in zip(axes,['energy_retained','normalized_stress']):
                ax.plot([r['dimensions'] for r in rows],[r[metric+'_mean'] for r in rows],style,label='All pool pairs' if split=='train' else 'Parent-child mutation pairs')
        for ax,title in zip(axes,['Squared-distance energy retained','Normalized distance stress']):
            ax.axvline(3,color='black',ls=':',label='Current k=3');ax.set(xlabel='Dimensions',ylabel=title,xlim=(1,plan['pool_size']-1));ax.grid(alpha=.2);ax.legend()
        fig.suptitle(f'N={n}: mutation-pool distance reconstruction')
        for ext in ['png','pdf']:fig.savefig(root/f'N{n}_mutation_pairs.{ext}',dpi=160)
        plt.close(fig)


def report(root,summary,plan,timings):
    selected=[]
    for n in plan['counts']:
        for cohort in ['uniform','visited','mutation_pool']:
            split='train' if cohort=='mutation_pool' else 'heldout'
            rows=[r for r in summary if r['n_points']==n and r['cohort']==cohort and r['method']=='FastMap' and r['split']==split]
            if not rows:continue
            current=next((r for r in rows if r['dimensions']==3),rows[-1])
            item={'n_points':n,'cohort':cohort,'k3_energy':current['energy_retained_mean'],'k3_stress':current['normalized_stress_mean'],'k3_neighbor_recall':current['neighbor_recall_mean']}
            for target in [.8,.9,.95]:
                eligible=[r['dimensions'] for r in rows if r['energy_retained_mean']>=target]
                item[f'dimensions_for_{int(100*target)}pct_energy']=min(eligible) if eligible else None
            selected.append(item)
    write_csv(root/'dimension_thresholds.csv',selected)
    text=['# FastMap dimension study','',
          f"Distance: susceptibility Frobenius norm at frequency {plan['distance']['frequency']}. No full-spectrum objective calls.",
          f"Training samples: {plan['training_samples']}; held-out samples: {plan['heldout_samples']}; pivot seeds: {plan['pivot_seeds']}.",
          f"Cohorts: {sorted(set(r['cohort'] for r in summary))}; mutation pool size if enabled: {plan['pool_size']}.",
          f"Total analysis time: {timings['total_seconds']:.3f} seconds.",'',
          'Energy retained = sum(projected distance squared) / sum(original distance squared). No rescaling or clipping.',
          'Normalized stress = sqrt(sum((original - projected) squared) / sum(original squared)). Lower is better.',
          f"Neighbor recall@{plan['neighbors']} measures neighborhood preservation, excluding self for training pairs.",
          'FastMap curves use nested prefixes from a single maximum-dimensional fit per pivot seed. Held-out layouts use query projection. PCA fits training layouts only.',
          'These metrics describe distance fidelity, not peak recall or optimization quality.',
          'For this Euclidean metric, expansion beyond numerical tolerance is an error. Sorted-site canonicalization can reorder particle rows after a small physical move.','',
          '[Curves](curves.csv) · [Aggregates](aggregate.csv) · [Thresholds](dimension_thresholds.csv) · [Timings](timings.json) · [Validation](validation.json)']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')


def notebook(root,path):
    images=sorted(root.glob('*_dimensions.png'))
    cells=[{'cell_type':'markdown','metadata':{},'source':'# Saved embedding dimension study\nAll computations are in the shared scripts.'},
           {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
            'source':"from pathlib import Path\nfrom IPython.display import display, Image\nimport pandas as pd\nOUTPUT = Path.cwd()\ndisplay(pd.read_csv(OUTPUT / 'aggregate.csv'))"}]
    for image in images:
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                      'source':f"display(Image(filename=str(OUTPUT / {image.name!r})))"})
    write_json(path,{'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':cells})


def run(config_path,root):
    start=time.perf_counter();torch.set_num_threads(1)
    plan=json.loads(config_path.read_text());base=json.loads(Path(plan['base_config']).read_text());plan['sampling']=base['solver']['sampling'];plan['_pool_records']=[]
    root.mkdir(parents=True,exist_ok=False);(root/'datasets').mkdir();(root/'source').mkdir()
    shutil.copy2(config_path,root/'input_plan.json');write_json(root/'base_config.json',base)
    _load_fastmap();from fastmap import FastMap
    repository=Path(__file__).resolve().parents[1]
    sources=[Path(__file__),Path(inspect.getfile(FastMap))]+[repository/name for name in ['distances.py','mutations.py','forward.py','problem.py']]
    hashes={}
    for i,source in enumerate(sources):
        dst=root/'source'/f'{i}_{source.name}';shutil.copy2(source,dst);hashes[str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(root/'provenance.json',{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'platform':platform.platform(),'device':'cpu','torch_threads':1,'source_sha256':hashes})
    rows=[];ordering=[];timings={'datasets':[],'fits':[]};rng=np.random.default_rng(plan['sample_seed']);validations=[]
    for n in plan['counts']:
        physical_config={**base['problem'],'n_points':n};problem=PlasmonProblem.from_config(physical_config)
        metric=SusceptibilityDistance(problem,frequency=plan['distance']['frequency'])
        for cohort,repeat,sites,mutation_pairs,train_count in datasets(plan,n,metric,rng):
            tag=f'N{n}_{cohort}_{repeat}';clock=time.perf_counter()
            signatures=np.array([metric.signature_from_sites(s) for s in sites]);signature_seconds=time.perf_counter()-clock
            if cohort=='mutation_pool':ordering.extend(ordering_diagnostics(sites,signatures,plan['_pool_records'][-1]))
            x=features(signatures);clock=time.perf_counter();d=cdist(x,x);distance_seconds=time.perf_counter()-clock
            for a,b in [(0,1),(1,2),(len(x)-2,len(x)-1)]:np.testing.assert_allclose(d[a,b],metric.between_signatures(signatures[a],signatures[b]),rtol=1e-12,atol=1e-12)
            np.savez_compressed(root/'datasets'/f'{tag}.npz',sites=np.asarray(sites),signatures=signatures,features=x,distances=d,train_count=train_count,mutation_pairs=np.asarray(mutation_pairs,dtype=int).reshape(-1,2))
            kmax=min(plan['max_dimensions'],train_count-1,x.shape[1]);metadata={'n_points':n,'cohort':cohort,'pool_repeat':repeat}
            timings['datasets'].append({**metadata,'signature_seconds':signature_seconds,'pairwise_distance_seconds':distance_seconds,'signature_diagnostics':{k:v for k,v in metric.diagnostics().items() if k!='signature_timing_samples'}})
            for seed in plan['pivot_seeds']:
                p,model,fit_seconds,query_seconds=project(FastMap,d,train_count,kmax,seed,plan)
                result=curves(x,p,d,train_count,kmax,{**metadata,'method':'FastMap','pivot_seed':seed},mutation_pairs,plan)
                np.savez_compressed(root/'datasets'/f'{tag}_seed{seed}_embedding.npz',coordinates=p,pivots=np.array([r[:3] for r in model.pivot_pairs]))
                rows.extend(result);timings['fits'].append({**metadata,'method':'FastMap','seed':seed,'max_dimensions':kmax,'fit_seconds':fit_seconds,'query_seconds':query_seconds})
                worst=max(r['energy_retained'] for r in result)
                if worst>1+1e-5:raise FloatingPointError(f'Noncontractive numerical projection in {tag}: energy={worst}')
                validations.append({'dataset':tag,'seed':seed,'query_reproduces_fit':True,'maximum_energy':worst})
            clock=time.perf_counter();center=x[:train_count].mean(axis=0);_,singular,vt=np.linalg.svd(x[:train_count]-center,full_matrices=False);p=(x-center)@vt[:kmax].T
            rows.extend(curves(x,p,d,train_count,kmax,{**metadata,'method':'PCA','pivot_seed':-1},mutation_pairs,plan))
            timings['fits'].append({**metadata,'method':'PCA','max_dimensions':kmax,'fit_query_and_metrics_seconds':time.perf_counter()-clock})
            np.savez_compressed(root/'datasets'/f'{tag}_PCA.npz',coordinates=p,singular_values=singular)
            print(json.dumps({'dataset':tag,'status':'complete','elapsed_seconds':time.perf_counter()-start}),flush=True)
    write_csv(root/'curves.csv',rows);write_csv(root/'single_move_ordering.csv',ordering);summary=aggregate(rows);write_csv(root/'aggregate.csv',summary)
    write_json(root/'pool_generation.json',plan.pop('_pool_records'));write_json(root/'resolved_plan.json',plan)
    timings['analysis_seconds']=time.perf_counter()-start;plot(root,summary,plan);timings['total_seconds']=time.perf_counter()-start;write_json(root/'timings.json',timings)
    write_json(root/'validation.json',{'status':'passed','original_distance_checks':True,'nested_prefixes':True,'no_rescaling_or_clipping':True,'projection_checks':validations})
    report(root,summary,plan,timings);notebook(root,root/'analysis.ipynb')
    write_json(root/'artifact_sha256.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_sha256.json'})
    print(f'Report: {root/"REPORT.md"}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=Path('runs/fastmap_dimensions.json'));p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();run(args.config,args.output)

if __name__=='__main__':main()
