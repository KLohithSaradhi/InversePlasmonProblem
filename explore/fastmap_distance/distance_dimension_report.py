"""Saved-data reports for the distance × dimension optimization comparison."""
from pathlib import Path
import json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .gradient_pilot_report import write_csv,individual
LABELS={'susceptibility':'Susceptibility Frobenius','bare_transitions':'Bare-transition Wasserstein-1'}
COLORS={'susceptibility':'#0072b2','bare_transitions':'#d55e00'}


def report(root):
    root=Path(root);state=json.loads((root/'suite.json').read_text());plan=json.loads((root/'config.json').read_text());plots=root/'plots';plots.mkdir(exist_ok=True)
    runs=[];scalars=[]
    for job in state['jobs']:
        folder=Path(job['output']);path=folder/'results.json'
        if not path.exists():continue
        result=json.loads(path.read_text())
        if not result.get('best_sites'):continue
        events=[json.loads(line) for line in (folder/'evaluations.jsonl').read_text().splitlines()];events=[e for e in events if e['within_budget']]
        m=result['objective_metrics'];diag=result.get('algorithm_diagnostics',{});kind=job['distance_kind']
        runs.append({'job':job,'result':result,'events':events,'folder':folder,'method':'fastmap','seed':job['seed'],'n':job['n_points'],'dimensions':job['dimensions'],'distance_kind':kind})
        scalars.append({'n_points':job['n_points'],'distance_kind':kind,'dimensions':job['dimensions'],'seed':job['seed'],'status':job['status'],
            'peak_loss':result['best_objective'],'strict_recall':m['peak_recall'],'strict_precision':m['peak_precision'],'analysis_MSE':m['spectrum_mse'],
            'best_encountered_recall':max(e['peak_recall'] for e in events),
            **{k:result[k] for k in ['budgeted_evaluations','computed_true_evaluations','search_wall_seconds','budget_overrun_seconds','objective_seconds','verification_seconds'] if k in result},
            'signature_seconds':result['distance']['signature_seconds'],'distance_seconds':result['distance']['distance_seconds'],
            'embedding_count':diag.get('embedding_count'),'rounds_completed':diag.get('rounds_completed')})
    write_csv(root/'run_summary.csv',scalars);aggregates=[]
    for n in plan['counts']:
        for kind in plan['distances']:
            for d in plan['dimensions']:
                rows=[r for r in scalars if r['n_points']==n and r['distance_kind']==kind and r['dimensions']==d and r['status']=='complete']
                a={'n_points':n,'distance_kind':kind,'dimensions':d,'complete':len(rows)}
                if rows:
                    for key in ['peak_loss','strict_recall','strict_precision','analysis_MSE','best_encountered_recall','budgeted_evaluations','search_wall_seconds','signature_seconds','distance_seconds','embedding_count','rounds_completed']:
                        if all(r.get(key) is not None for r in rows):a['mean_'+key]=statistics.mean(r[key] for r in rows);a['median_'+key]=statistics.median(r[key] for r in rows)
                aggregates.append(a)
    write_csv(root/'aggregate.csv',aggregates)
    lookup={(r['n_points'],r['distance_kind'],r['dimensions'],r['seed']):r for r in scalars if r['status']=='complete'}
    pairs=[];dimension_pairs=[]
    for n in plan['counts']:
        for seed in plan['seeds']:
            for d in plan['dimensions']:
                a=lookup.get((n,'susceptibility',d,seed));b=lookup.get((n,'bare_transitions',d,seed))
                if a and b:pairs.append({'n_points':n,'dimensions':d,'seed':seed,'comparison':'bare minus susceptibility',
                    **{key+'_difference':b[key]-a[key] for key in ['strict_recall','peak_loss','analysis_MSE','budgeted_evaluations']},
                    'bare_recall':b['strict_recall'],'susceptibility_recall':a['strict_recall'],'bare_peak_loss':b['peak_loss'],'susceptibility_peak_loss':a['peak_loss']})
                for kind in plan['distances']:
                    baseline=lookup.get((n,kind,3,seed));other=lookup.get((n,kind,d,seed))
                    if d!=3 and baseline and other:dimension_pairs.append({'n_points':n,'distance_kind':kind,'dimensions':d,'seed':seed,
                        **{key+'_difference':other[key]-baseline[key] for key in ['strict_recall','peak_loss','analysis_MSE','budgeted_evaluations']}})
    write_csv(root/'paired_distances.csv',pairs);write_csv(root/'paired_dimensions.csv',dimension_pairs)
    for n in plan['counts']:
        subset=[r for r in runs if r['n']==n]
        if not subset:continue
        fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
        for ax,key,label in zip(axes,['strict_recall','peak_loss','budgeted_evaluations'],['Strict peak recall (higher better)','True peak loss (lower better)','Budgeted full evaluations']):
            for kind in plan['distances']:
                means=[r for r in aggregates if r['n_points']==n and r['distance_kind']==kind and r['complete']]
                ax.plot([r['dimensions'] for r in means],[r['mean_'+key] for r in means],marker='o',color=COLORS[kind],lw=2,label=LABELS[kind])
                for seed in plan['seeds']:
                    values=sorted([r for r in scalars if r['n_points']==n and r['distance_kind']==kind and r['seed']==seed and r['status']=='complete'],key=lambda r:r['dimensions'])
                    ax.plot([r['dimensions'] for r in values],[r[key] for r in values],color=COLORS[kind],alpha=.22,lw=.8,marker='.')
            ax.set(xlabel='FastMap dimensions',ylabel=label,xticks=plan['dimensions']);ax.grid(alpha=.2)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=2);fig.suptitle(f'N={n}: equal search wall time; thick lines = means; thin lines = matched seeds')
        for ext in ['png','pdf']:fig.savefig(plots/f'N{n}_summary.{ext}',dpi=150)
        plt.close(fig)
        for d in plan['dimensions']:
            fig,axes=plt.subplots(3,len(plan['seeds']),figsize=(5.1*len(plan['seeds']),10.3),layout='constrained',squeeze=False)
            for column,seed in enumerate(plan['seeds']):
                for run in subset:
                    if run['dimensions']!=d or run['seed']!=seed:continue
                    e=run['events'];x=[r['elapsed_seconds'] for r in e]+[plan['seconds_per_trial']]
                    for row,key in enumerate(['best_objective','incumbent_peak_recall','incumbent_spectrum_mse']):
                        y=[r[key] for r in e];axes[row,column].step(x,y+[y[-1]],where='post',color=COLORS[run['distance_kind']],label=LABELS[run['distance_kind']])
                for row,label in enumerate(['True peak loss','Strict peak recall within 0.02','MSE: analysis only']):
                    axes[row,column].set(xlabel='Search wall seconds',ylabel=label,xlim=(0,plan['seconds_per_trial']));axes[row,column].grid(alpha=.2)
                axes[0,column].set_title(f'Seed {seed}')
            h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=2);fig.suptitle(f'N={n}, {d} dimensions: mutation and peak objective fixed')
            for ext in ['png','pdf']:fig.savefig(plots/f'N{n}_d{d}_curves.{ext}',dpi=150)
            plt.close(fig)
    if runs:
        with PdfPages(plots/'all_runs.pdf') as pdf:
            for run in runs:
                fig=individual(run);r=run['result'];fig.suptitle(f"N={run['n']} | {LABELS[run['distance_kind']]} | {run['dimensions']}D | seed {run['seed']}\nPeak loss {r['best_objective']:.6f}; strict recall {r['objective_metrics']['peak_recall']:.1%}; {r['budgeted_evaluations']} full evaluations")
                fig.savefig(run['folder']/'summary.png',dpi=130);pdf.savefig(fig);plt.close(fig)
    text=['# Bare transitions versus susceptibility across FastMap dimensions','',f"Status: **{state['status']}**. Search suite wall time: {state.get('elapsed_seconds',0)/60:.2f} minutes.",'',
        'Fresh paired trials compare susceptibility Frobenius distance at frequency 0.1 with uniform, unit-mass-normalized bare-transition Wasserstein-1. Dimensions are 3,8,12,16. Only distance and dimensions vary. Mutation mechanics and 50% local /30% relocation /20% restart mixture remain fixed, along with pool32, four starts, k-neighbors8, refit embedding, retention and16 evaluations per round.','',
        'Every N/seed uses the identical initial32-candidate pool for all eight arms; later starts and trajectories may diverge. Per-seed configurations run serially on one physical core in randomized order; three seed blocks run concurrently. Targets match the preceding pilots. True scores use the paired backend, gamma0.01 and6,001 frequencies. Each trial receives180 search wall seconds, including initialization, signatures, embedding, mutation, true scoring and logging. Late scores are saved and excluded. Final verification is independently timed outside search.','',
        'Only true peak loss selects incumbents; strict recall within0.02 is the primary reported metric at those incumbents. MSE remains analysis-only. Best encountered recall is a retrospective diagnostic. The previously reported baselines are not substituted.','',
        '| N | Distance | Dimensions | Complete | Mean strict recall | Mean precision | Mean peak loss | Mean full evaluations |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregates:
        if r['complete']:text.append(f"|{r['n_points']}|{LABELS[r['distance_kind']]}|{r['dimensions']}|{r['complete']}|{r['mean_strict_recall']:.1%}|{r['mean_strict_precision']:.1%}|{r['mean_peak_loss']:.6f}|{r['mean_budgeted_evaluations']:.1f}|")
    text+=['','## Paired distance comparisons','', '| N | Dimensions | Bare recall wins / ties / losses | Mean recall change | Mean peak-loss change |','|---:|---:|---:|---:|---:|']
    for n in plan['counts']:
        for d in plan['dimensions']:
            q=[r for r in pairs if r['n_points']==n and r['dimensions']==d]
            if not q:continue
            w=sum(r['strict_recall_difference']>1e-12 for r in q);t=sum(abs(r['strict_recall_difference'])<=1e-12 for r in q)
            text.append(f"|{n}|{d}|{w} / {t} / {len(q)-w-t}|{statistics.mean(r['strict_recall_difference'] for r in q)*100:+.2f} percentage points|{statistics.mean(r['peak_loss_difference'] for r in q):+.6f}|")
    text+=['','One target per N and three seeds give exploratory evidence. Better scalar peak loss and better strict recall can rank runs differently. These are optimization comparisons; no Euclidean distance-energy interpretation is imposed on Wasserstein embeddings.','',
        '[Every run PDF](plots/all_runs.pdf) · [Plot index](plots/INDEX.md) · [Run CSV](run_summary.csv) · [Aggregates](aggregate.csv) · [Paired distances](paired_distances.csv) · [Paired dimensions](paired_dimensions.csv)','']
    for n in plan['counts']:text.append(f'- N={n}: [summary](plots/N{n}_summary.png).')
    (root/'REPORT.md').write_text('\n'.join(text)+'\n');(plots/'INDEX.md').write_text('# Every distance/dimension trial\n\n'+'\n'.join(f"- [{r['job']['name']}](../trials/{r['job']['name']}/summary.png)" for r in runs)+'\n')
    print(f'Report: {root/"REPORT.md"}',flush=True)
