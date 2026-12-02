"""Saved-data-only plots and paired summaries for the gradient-move pilot."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

LABELS={'fastmap':'FastMap','random_hops':'Random hops + FastMap','gradient_hops':'Gradient-ranked hops + FastMap'}
COLORS={'fastmap':'#444444','random_hops':'#e69f00','gradient_hops':'#0072b2'}


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def load(root):
    state=json.loads((root/'suite.json').read_text());runs=[]
    for job in state['jobs']:
        folder=root/'trials'/job['name'];path=folder/'results.json'
        if not path.exists():continue
        result=json.loads(path.read_text());events=folder/'evaluations.jsonl'
        rows=[json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
        runs.append({'job':job,'result':result,'events':[e for e in rows if e['within_budget']],
                     'folder':folder,'method':job['method'],'seed':job['seed'],'n':job['n_points']})
    return state,runs


def curve(axis,run,key,label=True,*,x_key='elapsed_seconds'):
    events=run['events']
    if not events:return
    x=[e[x_key] for e in events];y=[e[key] for e in events]
    endpoint=(run['result']['budgeted_evaluations'] if x_key=='evaluation'
              else run['result']['wall_budget_seconds'])
    x.append(max(endpoint,x[-1]));y.append(y[-1])
    axis.step(x,y,where='post',label=LABELS[run['method']] if label else None,color=COLORS[run['method']],lw=1.5)


def individual(run,*,x_key='elapsed_seconds'):
    result=run['result'];metrics=result['objective_metrics'];events=run['events']
    with np.load(run['folder']/'best.npz') as a:
        positions=a['positions'];target_positions=a['target_positions'];f=a['frequencies'];s=a['spectrum'];t=a['target_spectrum']
    figure,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    xlabel='Objective evaluations' if x_key=='evaluation' else 'Search wall seconds'
    curve(axes[0,0],run,'best_objective',x_key=x_key);axes[0,0].set(xlabel=xlabel,ylabel='True peak loss',title='Peak-selected incumbent')
    axes[0,1].plot(f,t,color='black',lw=1,label='Target');axes[0,1].plot(f,s,color=COLORS[run['method']],lw=.8,label='Incumbent')
    axes[0,1].set(xlabel='Frequency',ylabel='FirstEELS',title='True gamma=0.01, full frequency grid');axes[0,1].legend()
    axes[1,0].scatter(target_positions[0],target_positions[1],s=40,marker='x',label='Target',color='black')
    axes[1,0].scatter(positions[0],positions[1],s=22,alpha=.7,label='Incumbent',color=COLORS[run['method']])
    axes[1,0].set(xlim=(-.025,1.025),ylim=(-.025,1.025),aspect='equal',xlabel='x',ylabel='y',title='Feasible grid layouts');axes[1,0].legend()
    curve(axes[1,1],run,'incumbent_spectrum_mse',False,x_key=x_key)
    axes[1,1].scatter([e[x_key] for e in events],[e['spectrum_mse'] for e in events],s=6,alpha=.3,color=COLORS[run['method']])
    axes[1,1].set(xlabel=xlabel,ylabel='Original spectrum MSE',title='Analysis only: line = peak-selected incumbent')
    if x_key=='evaluation':
        for axis in (axes[0,0],axes[1,1]):axis.set_xlim(1,max(2,events[-1]['evaluation']))
    for axis in axes.flat:axis.grid(alpha=.15)
    figure.suptitle(f"N={run['n']} | {LABELS[run['method']]} | seed {run['seed']}\nPeak loss {result['best_objective']:.6f}; strict recall {metrics['peak_recall']:.1%}; {result['budgeted_evaluations']} budgeted full evaluations",fontsize=13)
    return figure


def report(root):
    root=Path(root).resolve();state,runs=load(root);plan=json.loads((root/'config.json').read_text())
    plots=root/'plots';plots.mkdir(exist_ok=True)
    scalar=[]
    for r in runs:
        result=r['result'];m=result.get('objective_metrics')
        if m is None:continue
        scalar.append({'n_points':r['n'],'method':r['method'],'seed':r['seed'],'status':result['status'],'peak_loss':result['best_objective'],
            'strict_recall':m['peak_recall'],'strict_precision':m['peak_precision'],'analysis_MSE':m['spectrum_mse'],
            **{k:result[k] for k in ('budgeted_evaluations','computed_true_evaluations','search_wall_seconds','budget_overrun_seconds','objective_seconds','proxy_seconds','hop_ranking_seconds','gradient_calls','gradient_numerical_failures','cache_hits')},
            'verification_seconds':result.get('verification_seconds')})
    write_csv(root/'run_summary.csv',scalar)
    aggregate=[]
    for n in plan['counts']:
        for method in plan['methods']:
            rows=[r for r in scalar if r['n_points']==n and r['method']==method and r['status']=='complete']
            item={'n_points':n,'method':method,'completed':len(rows)}
            if rows:
                for key in ('peak_loss','strict_recall','strict_precision','analysis_MSE','budgeted_evaluations','objective_seconds','proxy_seconds','gradient_calls','gradient_numerical_failures','search_wall_seconds'):
                    item['mean_'+key]=statistics.mean(r[key] for r in rows)
                    item['median_'+key]=statistics.median(r[key] for r in rows)
            aggregate.append(item)
    write_csv(root/'aggregate.csv',aggregate)
    paired=[]
    lookup={(r['n_points'],r['method'],r['seed']):r for r in scalar if r['status']=='complete'}
    for n in plan['counts']:
        for seed in plan['seeds']:
            g=lookup.get((n,'gradient_hops',seed))
            if not g:continue
            for control in ('fastmap','random_hops'):
                b=lookup.get((n,control,seed))
                if b:paired.append({'n_points':n,'seed':seed,'control':control,'recall_difference':g['strict_recall']-b['strict_recall'],
                    'peak_loss_difference':g['peak_loss']-b['peak_loss'],'gradient_recall':g['strict_recall'],'control_recall':b['strict_recall'],
                    'gradient_evaluations':g['budgeted_evaluations'],'control_evaluations':b['budgeted_evaluations']})
    write_csv(root/'paired_comparisons.csv',paired)
    for n in plan['counts']:
        subset=[r for r in runs if r['n']==n and r['result'].get('best_sites')]
        if not subset:continue
        figure,axes=plt.subplots(3,len(plan['seeds']),figsize=(5.2*len(plan['seeds']),10.8),layout='constrained',squeeze=False)
        for column,seed in enumerate(plan['seeds']):
            for run in subset:
                if run['seed']!=seed:continue
                for row,key in enumerate(('best_objective','incumbent_peak_recall','incumbent_spectrum_mse')):curve(axes[row,column],run,key)
            for row,title in enumerate(('True peak loss','Strict peak recall within 0.02','Analysis-only MSE')):
                axes[row,column].set(xlabel='Search wall seconds',ylabel=title,xlim=(0,plan['seconds_per_trial']))
                axes[row,column].grid(alpha=.2)
            axes[0,column].set_title(f'Seed {seed}')
        handles,labels=axes[0,0].get_legend_handles_labels();figure.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=9)
        figure.suptitle(f'N={n}: equal wall-time comparison; all true evaluations use 6,001 frequencies',fontsize=14)
        for extension in ('png','pdf'):figure.savefig(plots/f'N{n}_curves.{extension}',dpi=150)
        plt.close(figure)
        rows=[r for r in aggregate if r['n_points']==n and r['completed']]
        figure,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
        for axis,key,title in zip(axes,('strict_recall','peak_loss','budgeted_evaluations'),('Strict recall (higher better)','Peak loss (lower better)','Full evaluations within budget')):
            y=np.arange(len(rows));axis.barh(y,[r['mean_'+key] for r in rows],color=[COLORS[r['method']] for r in rows],alpha=.6)
            for i,item in enumerate(rows):
                values=[r[key] for r in scalar if r['n_points']==n and r['method']==item['method']]
                axis.scatter(values,i+np.linspace(-.1,.1,len(values)),c='black',s=20,zorder=3)
            axis.set(yticks=y,yticklabels=[LABELS[r['method']] for r in rows] if axis is axes[0] else [],title=title);axis.invert_yaxis();axis.grid(axis='x',alpha=.2)
        figure.suptitle(f'N={n}: bars are means; dots are individual seeds')
        for extension in ('png','pdf'):figure.savefig(plots/f'N{n}_summary.{extension}',dpi=150)
        plt.close(figure)
    completed=[r for r in runs if r['result'].get('best_sites')]
    if completed:
        with PdfPages(plots/'all_runs.pdf') as pdf:
            for run in completed:
                figure=individual(run);figure.savefig(run['folder']/'summary.png',dpi=130);pdf.savefig(figure);plt.close(figure)
    text=['# Gradient-ranked legal moves: equal-wall-time pilot','',f"Status: **{state['status']}**. Search-phase suite wall time: {state.get('elapsed_seconds',0):.1f} seconds.",'',
        'Three methods share the same true peak objective, paired forward backend, target per N, seeded initial FastMap trajectory, and wall-time budget. '
        'The hybrid methods use the first four FastMap evaluations, then three legal local hops followed by one FastMap exploration request. '
        'The random-hop arm isolates the value of gradient ranking from the value of using local hops.','',
        'The gradient proxy uses broadened responses and a CDF discrepancy plus a log-total-intensity penalty. It only ranks proposals. '
        'Every full evaluation uses the original gamma=0.01 and 6,001-frequency spectrum; only true peak loss selects incumbents. '
        'Full-spectrum MSE is logged for analysis and never selects a candidate. Proxy setup, forward/backward, hop ranking, distance/signature work, and logging consume the search budget.','',
        'A completed full score is eligible only if its spectrum and scoring finish before the deadline. In-flight evaluations finishing later are logged and excluded from the primary results. '
        'Final independent verification is outside the search budget for every method. Strict recall is reported at the peak-selected incumbent.','',
        '| N | Method | Complete | Mean strict recall | Mean precision | Mean peak loss | Mean full evaluations | Mean proxy seconds |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in aggregate:
        if row['completed']:text.append(f"| {row['n_points']} | {LABELS[row['method']]} | {row['completed']} | {row['mean_strict_recall']:.1%} | {row['mean_strict_precision']:.1%} | {row['mean_peak_loss']:.6f} | {row['mean_budgeted_evaluations']:.1f} | {row['mean_proxy_seconds']:.2f} |")
    text+=['','## Paired results','']
    for n in plan['counts']:
        for control in ('fastmap','random_hops'):
            pairs=[r for r in paired if r['n_points']==n and r['control']==control]
            if pairs:
                wins=sum(r['recall_difference']>1e-12 for r in pairs);ties=sum(abs(r['recall_difference'])<=1e-12 for r in pairs)
                text.append(f"- N={n}, gradient versus {LABELS[control]}: strict-recall wins {wins}/{len(pairs)}, ties {ties}; mean recall difference {statistics.mean(r['recall_difference'] for r in pairs):+.1%}; mean peak-loss difference {statistics.mean(r['peak_loss_difference'] for r in pairs):+.6f}.")
    text+=['','Three seeds and one target per size are exploratory. A lower peak loss can coincide with lower strict recall. '
        'Gradient-hop results should be compared with both ordinary FastMap and the matched random-hop control. '
        'Per-seed configurations run serially on the same physical CPU; seed blocks run concurrently in randomized method/size order.','',
        '[Every run](run_summary.csv) · [Paired comparisons](paired_comparisons.csv) · [All run plots PDF](plots/all_runs.pdf)','']
    for n in plan['counts']:text.append(f'- N={n}: [summary](plots/N{n}_summary.png) · [loss/recall/MSE curves](plots/N{n}_curves.png).')
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    index=['# Individual pilot runs','','| Run | Plot |','|---|---|']+[f"| {r['job']['name']} | [Open](../trials/{r['job']['name']}/summary.png) |" for r in completed]
    (plots/'INDEX.md').write_text('\n'.join(index)+'\n')
    print(f'Report: {root/"REPORT.md"}',flush=True)
