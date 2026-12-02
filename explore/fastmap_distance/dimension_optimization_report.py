"""Saved-data reports for the controlled FastMap dimension comparison."""
from pathlib import Path
import json
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .gradient_pilot_report import write_csv,individual

COLORS={3:'#444444',8:'#009e73',12:'#0072b2',16:'#d55e00'}


def report(root):
    root=Path(root);state=json.loads((root/'suite.json').read_text());plan=json.loads((root/'config.json').read_text())
    plots=root/'plots';plots.mkdir(exist_ok=True);runs=[];scalar=[]
    for job in state['jobs']:
        folder=Path(job['output']);path=folder/'results.json'
        if not path.exists():continue
        result=json.loads(path.read_text())
        if not result.get('best_sites'):continue
        events=[json.loads(x) for x in (folder/'evaluations.jsonl').read_text().splitlines()];events=[x for x in events if x['within_budget']]
        metrics=result['objective_metrics'];d=job['dimensions']
        runs.append({'job':job,'result':result,'events':events,'folder':folder,'method':'fastmap','seed':job['seed'],'n':job['n_points'],'dimensions':d})
        diagnostics=result.get('algorithm_diagnostics',{})
        scalar.append({'n_points':job['n_points'],'dimensions':d,'seed':job['seed'],'status':job['status'],
            'peak_loss':result['best_objective'],'strict_recall':metrics['peak_recall'],'strict_precision':metrics['peak_precision'],
            'analysis_MSE':metrics['spectrum_mse'],'best_encountered_recall':max(e['peak_recall'] for e in events),
            **{k:result[k] for k in ['budgeted_evaluations','computed_true_evaluations','search_wall_seconds','budget_overrun_seconds','objective_seconds','verification_seconds'] if k in result},
            'signature_seconds':result['distance']['signature_seconds'],'embedding_count':diagnostics.get('embedding_count'),
            'rounds_completed':diagnostics.get('rounds_completed'),'rounds_started':diagnostics.get('rounds_started')})
    write_csv(root/'run_summary.csv',scalar);aggregate=[]
    for n in plan['counts']:
        for d in plan['dimensions']:
            rows=[r for r in scalar if r['n_points']==n and r['dimensions']==d and r['status']=='complete'];item={'n_points':n,'dimensions':d,'complete':len(rows)}
            if rows:
                for key in ['peak_loss','strict_recall','strict_precision','analysis_MSE','budgeted_evaluations','search_wall_seconds','signature_seconds','embedding_count','rounds_completed','best_encountered_recall']:
                    if all(r.get(key) is not None for r in rows):
                        item['mean_'+key]=statistics.mean(r[key] for r in rows);item['median_'+key]=statistics.median(r[key] for r in rows)
            aggregate.append(item)
    write_csv(root/'aggregate.csv',aggregate);lookup={(r['n_points'],r['dimensions'],r['seed']):r for r in scalar if r['status']=='complete'};pairs=[]
    for n in plan['counts']:
        for seed in plan['seeds']:
            baseline=lookup.get((n,3,seed))
            if baseline is None:continue
            for d in plan['dimensions']:
                other=lookup.get((n,d,seed))
                if d==3 or other is None:continue
                pairs.append({'n_points':n,'dimensions':d,'seed':seed,'baseline_dimensions':3,
                    **{key+'_difference':other[key]-baseline[key] for key in ['strict_recall','peak_loss','analysis_MSE','budgeted_evaluations']},
                    'strict_recall':other['strict_recall'],'baseline_strict_recall':baseline['strict_recall'],
                    'peak_loss':other['peak_loss'],'baseline_peak_loss':baseline['peak_loss']})
    write_csv(root/'paired_comparisons.csv',pairs)
    for n in plan['counts']:
        subset=[r for r in runs if r['n']==n]
        if not subset:continue
        fig,axes=plt.subplots(3,len(plan['seeds']),figsize=(5.2*len(plan['seeds']),10.5),layout='constrained',squeeze=False)
        for column,seed in enumerate(plan['seeds']):
            for run in subset:
                if run['seed']!=seed:continue
                e=run['events'];x=[r['elapsed_seconds'] for r in e]+[plan['seconds_per_trial']]
                for row,key in enumerate(['best_objective','incumbent_peak_recall','incumbent_spectrum_mse']):
                    y=[r[key] for r in e];axes[row,column].step(x,y+[y[-1]],where='post',label=f"{run['dimensions']} dimensions",color=COLORS.get(run['dimensions']))
            for row,label in enumerate(['True peak loss','Strict peak recall within 0.02','MSE: analysis only']):
                axes[row,column].set(xlabel='Search wall seconds',ylabel=label,xlim=(0,plan['seconds_per_trial']));axes[row,column].grid(alpha=.2)
            axes[0,column].set_title(f'Seed {seed}')
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=4);fig.suptitle(f'N={n}: dimension comparison, unchanged mutation and true peak objective')
        for ext in ['png','pdf']:fig.savefig(plots/f'N{n}_curves.{ext}',dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
        for ax,key,label in zip(axes,['strict_recall','peak_loss','budgeted_evaluations'],['Strict peak recall (higher better)','True peak loss (lower better)','Budgeted full evaluations']):
            means=[r for r in aggregate if r['n_points']==n and r['complete']]
            ax.plot([r['dimensions'] for r in means],[r['mean_'+key] for r in means],color='#0072b2',marker='o',label='Mean')
            for seed in plan['seeds']:
                values=sorted([r for r in scalar if r['n_points']==n and r['seed']==seed and r['status']=='complete'],key=lambda r:r['dimensions'])
                ax.plot([r['dimensions'] for r in values],[r[key] for r in values],color='gray',marker='.',alpha=.4,lw=.8)
            ax.set(xlabel='FastMap dimensions',ylabel=label,xticks=plan['dimensions']);ax.grid(alpha=.2)
        fig.suptitle(f'N={n}: thick line = mean; thin lines = matched seeds')
        for ext in ['png','pdf']:fig.savefig(plots/f'N{n}_summary.{ext}',dpi=150)
        plt.close(fig)
    if runs:
        with PdfPages(plots/'all_runs.pdf') as pdf:
            for run in runs:
                fig=individual(run);r=run['result'];fig.suptitle(f"N={run['n']} | {run['dimensions']} FastMap dimensions | seed {run['seed']}\nTrue peak loss {r['best_objective']:.6f}; strict recall {r['objective_metrics']['peak_recall']:.1%}; {r['budgeted_evaluations']} budgeted evaluations")
                fig.savefig(run['folder']/'summary.png',dpi=130);pdf.savefig(fig);plt.close(fig)
    text=['# Controlled FastMap dimension comparison','',f"Status: **{state['status']}**. Search suite wall time: {state.get('elapsed_seconds',0)/60:.2f} minutes.",'',
        'Only embedding dimensions vary: 3,8,12,16. All trials use ordinary FastMap, the same susceptibility distance at0.1, the same peak objective, paired forward backend, true gamma0.01 and6,001 frequencies. Mutation remains50% local /30% relocation /20% restart, with unchanged legality, relocation limit and duplicate handling. Pool size32, four starts, k-neighbors8, refit embedding, retention, and16 evaluations per round remain fixed.','',
        'Each N/seed shares its initial32-candidate pool across dimensions; evaluated starts and subsequent proposals may differ. Each seed runs serially on a dedicated physical core in randomized N/dimension order. Seed blocks run concurrently. Three minutes of search wall time include initialization, signature/embedding work, logging and true evaluations. Scores completing after the deadline are logged and excluded from selection. Final independent verification is timed outside the search budget.','',
        'Only true peak loss selects the incumbent. Strict recall is reported at that incumbent. Original full-spectrum MSE stays analysis-only. Best encountered recall is a retrospective diagnostic and does not select the result.','',
        '| N | Dimensions | Complete | Mean strict recall | Mean precision | Mean peak loss | Mean full evaluations | Mean rounds completed |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in aggregate:
        if r['complete']:text.append(f"|{r['n_points']}|{r['dimensions']}|{r['complete']}|{r['mean_strict_recall']:.1%}|{r['mean_strict_precision']:.1%}|{r['mean_peak_loss']:.6f}|{r['mean_budgeted_evaluations']:.1f}|{r['mean_rounds_completed']:.1f}|")
    text+=['','## Paired comparisons against three dimensions','']
    for n in plan['counts']:
        for d in plan['dimensions']:
            q=[r for r in pairs if r['n_points']==n and r['dimensions']==d]
            if not q:continue
            wins=sum(r['strict_recall_difference']>1e-12 for r in q);ties=sum(abs(r['strict_recall_difference'])<=1e-12 for r in q)
            text.append(f"- N={n}, d={d}: recall wins/ties/losses {wins}/{ties}/{len(q)-wins-ties}; mean recall change {statistics.mean(r['strict_recall_difference'] for r in q)*100:+.2f} percentage points; mean peak-loss change {statistics.mean(r['peak_loss_difference'] for r in q):+.6f}.")
    text+=['','One target per N and three seeds provide exploratory evidence. Better distance reconstruction alone does not establish better optimization. A lower peak loss can coincide with lower strict recall. These are fresh matched baseline runs; previous pilot baselines are not substituted.','',
        '[All run plots](plots/all_runs.pdf) · [Run CSV](run_summary.csv) · [Aggregates](aggregate.csv) · [Paired comparisons](paired_comparisons.csv)','']
    for n in plan['counts']:text.append(f'- N={n}: [curves](plots/N{n}_curves.png) · [summary](plots/N{n}_summary.png).')
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    (plots/'INDEX.md').write_text('# Individual runs\n\n'+'\n'.join(f"- [{r['job']['name']}](../trials/{r['job']['name']}/summary.png)" for r in runs)+'\n')
    print(f'Report: {root/"REPORT.md"}',flush=True)
