"""Tables, plots and PDF for the paired algorithm sweep; saved-data analysis only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .descriptor_study import write_csv
from .plot_descriptor_runs import individual_figure


def load(root):
    state = json.loads((root/'sweep.json').read_text())
    records = []
    for job in state['jobs']:
        if job['stage']=='fine':
            continue
        folder = Path(job['output'])
        # Allow plotting an archive that has been moved.
        if not folder.exists():
            folder = root/'trials'/job['name']
        result = (json.loads((folder/'results.json').read_text())
                  if job['status']=='complete' and (folder/'results.json').exists() else None)
        meta = json.loads((folder/'metadata.json').read_text()) if (folder/'metadata.json').exists() else {}
        path = folder/'evaluations.jsonl'
        events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        record = {**job,'folder':folder,'result':result,'metadata':meta,'events':events}
        if result is not None:
            metrics = result['objective_metrics']
            record.update(peak_loss=result['best_objective'],analysis_mse=result['spectrum_mse'],
                peak_recall=metrics['peak_recall'],peak_precision=metrics['peak_precision'],
                mean_frequency_error=metrics['mean_assigned_frequency_error'],
                detected_peaks=metrics['candidate_peak_count'],target_peaks=metrics['target_peak_count'],
                recorded_wall_seconds=meta['elapsed_seconds'],
                signature_seconds=result['diagnostics']['distance']['signature_seconds'],
                objective_seconds=result['diagnostics']['objective_total_seconds'],
                objective_evaluations=result['objective_evaluations'])
        records.append(record)
    return state,records


def aggregates(records):
    result = []
    for stage in ('screening','confirmation'):
        names = list(dict.fromkeys(r['variant'] for r in records if r['stage']==stage))
        for name in names:
            all_rows = [r for r in records if r['stage']==stage and r['variant']==name]
            rows = [r for r in all_rows if r['status']=='complete' and r['result'] is not None]
            row = {'stage':stage,'variant':name,'label':all_rows[0]['label'],
                   'scheduled':len(all_rows),'completed':len(rows),
                   'failed':sum(r['status']=='failed' for r in all_rows)}
            if rows:
                for key in ('peak_loss','analysis_mse','peak_recall','peak_precision','mean_frequency_error',
                            'process_seconds','recorded_wall_seconds','signature_seconds','objective_seconds'):
                    values = [r[key] for r in rows if r.get(key) is not None]
                    if values:
                        row[f'mean_{key}']=statistics.mean(values)
                        row[f'median_{key}']=statistics.median(values)
                row.update(min_peak_loss=min(r['peak_loss'] for r in rows),max_peak_loss=max(r['peak_loss'] for r in rows))
            result.append(row)
    return result


def stage_plots(records,stage,output):
    rows = [r for r in records if r['stage']==stage and r['result'] is not None]
    if not rows:
        return
    names = list(dict.fromkeys(r['variant'] for r in rows))
    seeds = sorted({r['seed'] for r in rows})
    colors = dict(zip(names,plt.cm.tab20.colors))
    fig,axes = plt.subplots(2,len(seeds),figsize=(5.3*len(seeds),9),squeeze=False,sharey=True,layout='constrained')
    for column,seed in enumerate(seeds):
        for row in rows:
            if row['seed']!=seed:
                continue
            events = row['events']
            y = [e['best_objective'] for e in events]
            axes[0,column].step([e['evaluation'] for e in events],y,where='post',lw=1.4,
                               color=colors[row['variant']],label=row['label'])
            axes[1,column].step([e['elapsed_seconds'] for e in events],y,where='post',lw=1.4,color=colors[row['variant']])
        axes[0,column].set(title=f'Seed {seed}',xlabel='Fresh objective evaluations')
        axes[1,column].set(xlabel='Recorded run elapsed seconds')
        for axis in axes[:,column]:
            axis.grid(alpha=.2)
            if column==0:
                axis.set_ylabel('Best peak assignment loss')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=min(4,len(names)),fontsize=8)
    fig.suptitle(f'{stage.title()}: susceptibility distance, peak objective fixed',fontsize=15)
    for extension in ('png','pdf'):
        fig.savefig(output/f'{stage}_convergence.{extension}',dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(1,len(seeds),figsize=(5.3*len(seeds),4.8),squeeze=False,layout='constrained')
    for col,seed in enumerate(seeds):
        axis=axes[0,col]
        for row in rows:
            if row['seed']==seed:
                axis.plot([e['evaluation'] for e in row['events']],
                          [e['incumbent_spectrum_mse'] for e in row['events']],
                          color=colors[row['variant']],lw=1.3,label=row['label'])
        axis.set(title=f'Seed {seed}',xlabel='Fresh objective evaluations',ylabel='MSE at peak-selected incumbent')
        axis.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=min(4,len(names)),fontsize=8)
    fig.suptitle(f'{stage.title()}: original MSE for analysis only (zero selection weight)',fontsize=14)
    for extension in ('png','pdf'):
        fig.savefig(output/f'{stage}_mse_analysis.{extension}',dpi=160)
    plt.close(fig)

    summary=sorted([r for r in aggregates(rows) if r['stage']==stage],key=lambda r:r.get('mean_peak_loss',float('inf')))
    fig,axes=plt.subplots(1,3,figsize=(17,max(5,.5*len(summary)+1)),layout='constrained')
    for axis,key,title in zip(axes,('peak_loss','peak_recall','process_seconds'),
                              ('Peak loss (lower is better)','Strict peak recall within 0.02','Whole-process seconds')):
        y=np.arange(len(summary))
        values=[r['mean_'+key] for r in summary]
        axis.barh(y,values,color=['#333333' if r['variant']=='baseline' else '#4c78a8' for r in summary],alpha=.65)
        for index,item in enumerate(summary):
            sample=[r[key] for r in rows if r['variant']==item['variant']]
            axis.scatter(sample,index+np.linspace(-.10,.10,len(sample)),c='black',s=18,zorder=3)
        axis.set(yticks=y,yticklabels=[r['label'] for r in summary] if axis is axes[0] else [],title=title)
        axis.invert_yaxis();axis.grid(axis='x',alpha=.2)
    fig.suptitle(f'{stage.title()}: bars are means; points are individual seeds',fontsize=14)
    for extension in ('png','pdf'):
        fig.savefig(output/f'{stage}_summary.{extension}',dpi=160)
    plt.close(fig)


def report(root):
    root=Path(root).resolve()
    state,records=load(root)
    plan=json.loads((root/'config.json').read_text())
    summary=aggregates(records)
    scalar_rows=[{k:v for k,v in r.items() if k not in ('result','events','metadata','folder','command')} for r in records]
    write_csv(root/'run_summary.csv',scalar_rows)
    write_csv(root/'aggregate.csv',summary)
    plots=root/'plots';plots.mkdir(exist_ok=True)
    for stage in ('screening','confirmation'):
        stage_plots(records,stage,plots)
    completed=[r for r in records if r['result'] is not None]
    if completed:
        with PdfPages(plots/'all_runs.pdf') as pdf:
            for row in completed:
                figure=individual_figure({'method':'susceptibility','seed':row['seed'],'target_index':0,
                    'result':row['result'],'metadata':row['metadata'],'config':{},'events':row['events']})
                figure.suptitle(f"{row['stage'].title()} | {row['label']} | seed {row['seed']}",fontsize=14)
                pdf.savefig(figure);plt.close(figure)
    text=['# Susceptibility algorithm sweep','',f"Status: **{state['status']}**; experiment wall time {state.get('elapsed_seconds',0):.1f} seconds.",'',
          'The susceptibility distance was chosen because it had the lowest mean and median peak loss in the preceding distance pilot. '
          'Physics, target, peak objective, distance frequency and numerical precision were held fixed. '
          'Full-spectrum MSE is logged for analysis and never used for ranking or selection.','',
          'Screening varies one setting or one proposal-mixture block at a time. Configurations are randomly ordered within each seed. '
          'Each seed block runs serially on a dedicated physical CPU, with one Torch/BLAS thread; blocks run concurrently. '
          'Compare elapsed times within this sweep, rather than pooling historical sequential timings. Shared host resources can still affect timing.','']
    for stage in ('screening','confirmation'):
        group=sorted([r for r in summary if r['stage']==stage],key=lambda r:r.get('mean_peak_loss',float('inf')))
        if not group:
            continue
        text += [f'## {stage.title()}','',
            '| Configuration | Completed | Mean peak loss | Median peak loss | Mean strict recall | Mean analysis MSE | Mean process seconds |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for row in group:
            if not row['completed']:
                text.append(f"| {row['label']} | 0/{row['scheduled']} | — | — | — | — | — |")
            else:
                text.append(f"| {row['label']} | {row['completed']}/{row['scheduled']} | {row['mean_peak_loss']:.6f} | "
                    f"{row['median_peak_loss']:.6f} | {row['mean_peak_recall']:.3f} | {row['mean_analysis_mse']:.6f} | {row['mean_process_seconds']:.1f} |")
        text += ['',f'[Convergence](plots/{stage}_convergence.png) · [MSE analysis](plots/{stage}_mse_analysis.png) · [Summary](plots/{stage}_summary.png)','']
    selection=root/'selection.json'
    if selection.exists():
        selected=json.loads(selection.read_text())
        text += ['## Confirmation selection','',f"Selected: {', '.join(selected['selected'])}.",
            'The two challengers were selected by screening mean peak loss, with median and ID as deterministic tie-breaks. '
            'The baseline was included regardless of its screening rank. Confirmation uses fresh seeds and equal, doubled evaluation budgets '
            'for all three configurations. MSE did not enter selection.','']
    confirmation=[r for r in summary if r['stage']=='confirmation' and r['completed']==len(plan['confirmation']['seeds'])]
    if confirmation:
        ranked=sorted(confirmation,key=lambda r:(r['mean_peak_loss'],r['median_peak_loss'],r['variant']))
        best=ranked[0];baseline=next((r for r in ranked if r['variant']=='baseline'),None)
        text += ['## Held-out result','',f"Lowest confirmation mean peak loss: **{best['label']}**, {best['mean_peak_loss']:.6f}."]
        if baseline:
            delta=baseline['mean_peak_loss']-best['mean_peak_loss']
            text.append(f"Baseline mean: {baseline['mean_peak_loss']:.6f}; absolute difference: {delta:.6f}.")
        text += ['This remains exploratory: two confirmation seeds and one target are not sufficient for a general ranking. '
                 'A lower averaged peak loss does not establish linewidth-level reconstruction; strict precision/recall are reported separately.','']
    fine=list(root.glob('fine_*.json'))
    if fine:
        text += ['## Fine-grid checks','','| Run | Peak loss (48,001 points) | Strict recall | Mean assigned frequency error | Analysis MSE |',
                 '|---|---:|---:|---:|---:|']
        for path in sorted(fine):
            item=json.loads(path.read_text());metrics=item['fine_objective_metrics']
            text.append(f"| {item['run']} | {item['fine_objective']:.6f} | {metrics['peak_recall']:.3f} | "
                        f"{metrics['mean_assigned_frequency_error']:.6f} | {metrics['spectrum_mse']:.6f} |")
        text += ['']
    failed=[r for r in records if r['status']!='complete']
    if failed:
        text += ['## Incomplete/failed trials','']+[f"- {r['name']}: {r['status']}" for r in failed]+['']
    text += ['## Artifacts','','[All individual plots, PDF](plots/all_runs.pdf) · [Every run, CSV](run_summary.csv) · '
             '[Aggregates](aggregate.csv) · [Exact input plan](config.json)','',
             'Each trial retains config snapshots, live peak/MSE records, individual summary plots, timings, source/library provenance '
             'and a SQLite computation checkpoint. The objective and MSE records come from the same spectrum calculation; '
             'MSE has zero optimization weight. Worker CPU affinity and whole-process timing are in sweep.json.','']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    index=['# All algorithm configurations','', '[Results](../REPORT.md) · [All runs PDF](all_runs.pdf)','',
           '| Stage | Configuration | Seed | Status | Peak loss | Individual plot |','|---|---|---:|---|---:|---|']
    for row in records:
        score=f"{row['peak_loss']:.6f}" if row.get('peak_loss') is not None else '—'
        path=f"../trials/{row['name']}/summary.png"
        index.append(f"| {row['stage']} | {row['label']} | {row['seed']} | {row['status']} | {score} | [Open]({path}) |")
    (plots/'INDEX.md').write_text('\n'.join(index)+'\n')
    shutil.copyfile(__file__,root/'validation/report_source.py')
    write_csv(root/'fine_checks.csv',[{'source':p.name,**json.loads(p.read_text())} for p in fine])
    print(f'Report saved: {root/"REPORT.md"}',flush=True)
