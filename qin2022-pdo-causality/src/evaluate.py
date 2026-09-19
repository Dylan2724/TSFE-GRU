"""Paired seed inference and shared circular-block resampling of test origins."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['R', 'RMSE', 'MAE']
MODELS = ['Persistence', 'AR', 'GRU', 'SGRU-centered', 'SGRU-causal', 'SGRU-rolling',
          'SAR-centered', 'SAR-causal']
REPORTED = dict(R=[.949,.964,.944,.822,.725,.645],
                RMSE=[.346,.296,.368,.650,.817,.933],
                MAE=[.274,.234,.297,.518,.657,.738])
COLORS = {'SGRU-centered':'#ca4d32', 'SGRU-causal':'#197c9e', 'SGRU-rolling':'#5a7c35',
          'GRU':'#7758a1', 'Persistence':'#777777', 'AR':'#323c46'}

def score(truth, pred, axis=-2):
    error = pred-truth
    a = pred-pred.mean(axis=axis, keepdims=True)
    b = truth-truth.mean(axis=axis, keepdims=True)
    denominator = np.sqrt(np.sum(a*a, axis=axis)*np.sum(b*b, axis=axis))
    correlation = np.divide(np.sum(a*b, axis=axis), denominator,
                            out=np.full_like(denominator, np.nan), where=denominator>0)
    return np.stack((correlation, np.sqrt(np.mean(error**2, axis=axis)),
                     np.mean(np.abs(error), axis=axis)), axis=-1)

def holm(pvalues):
    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.minimum(1, np.maximum.accumulate(pvalues[order]*(len(pvalues)-np.arange(len(pvalues)))))
    output = np.empty_like(adjusted); output[order] = adjusted
    return output

def difference(a, b):
    # Positive always means centered has higher skill.
    return (a-b)*np.array([1., -1., -1.])

def seed_inference(a, b, rng, repetitions=10000):
    delta = difference(a, b)
    n = len(delta)
    boot = delta[rng.integers(0, n, (repetitions, n))].mean(axis=1)
    rows = []
    for lead in range(6):
        for j, metric in enumerate(METRICS):
            d = delta[:, lead, j]
            if n < 2:
                wp = tp = np.nan
            elif np.all(d == 0):
                wp = tp = 1.
            else:
                wp = float(stats.wilcoxon(d, alternative='two-sided').pvalue)
                tp = float(stats.ttest_1samp(d, 0).pvalue)
            lo, hi = np.quantile(boot[:, lead, j], [.025, .975])
            rows.append(dict(lead=lead+1, metric=metric, delta_mean=d.mean(),
                delta_std=d.std(ddof=1) if n>1 else np.nan, seed_ci_low=lo, seed_ci_high=hi,
                wilcoxon_p=wp, paired_t_p=tp, n_seeds=n))
    df = pd.DataFrame(rows)
    df['wilcoxon_holm_p'] = holm(df.wilcoxon_p)
    df['paired_t_holm_p'] = holm(df.paired_t_p)
    return df

def block_inference(truth, a, b, rng, block=24, repetitions=2000):
    """Same time indices for all seeds/methods/leads; average individual-model skill.

    No averaging of predictions before scoring (that would evaluate an ensemble).
    Circular blocks preserve dependence within each block. Fixed 30-seed set.
    """
    n = len(truth)
    observed = difference(score(truth, a), score(truth, b)).mean(axis=0)
    samples = []
    for start in range(0, repetitions, 40):
        count = min(40, repetitions-start)
        starts = rng.integers(0, n, (count, int(np.ceil(n/block))))
        indices = ((starts[:, :, None]+np.arange(block)) % n).reshape(count, -1)[:, :n]
        at = score(truth[indices], a[:, indices, :])
        bt = score(truth[indices], b[:, indices, :])
        samples.append(difference(at, bt).mean(axis=0))
    samples = np.concatenate(samples, axis=0)
    ci = np.quantile(samples, [.025,.975], axis=0)
    # Centered bootstrap approximation under H0; finite-resample correction.
    p = (1+np.sum(np.abs(samples-observed)>=np.abs(observed), axis=0))/(repetitions+1)
    rows = [dict(lead=l+1, metric=m, delta_mean=observed[l,j],
                 time_ci_low=ci[0,l,j], time_ci_high=ci[1,l,j], bootstrap_centered_p=p[l,j],
                 block_months=block, bootstrap_repetitions=repetitions)
            for l in range(6) for j,m in enumerate(METRICS)]
    df = pd.DataFrame(rows)
    df['bootstrap_holm_p'] = holm(df.bootstrap_centered_p)
    return df

def figures(summary, significance, directory, window=13):
    directory.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
        'axes.spines.top':False, 'axes.spines.right':False, 'figure.dpi':140,
        'savefig.dpi':220})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    radius=window//2
    weights_center=np.ones(window)/window if window%2 else np.array([.5]+[1]*(window-1)+[.5])/window
    for ax, name, offsets, weights in [
        (axes[0], 'Centered: future information used', np.arange(-radius,radius+1), weights_center),
        (axes[1], 'Causal: available at forecast origin', np.arange(1-window,1), np.ones(window)/window)]:
        colors = ['#ca4d32' if i>0 else '#197c9e' for i in offsets]
        ax.bar(offsets, weights, color=colors, width=.65)
        ax.axvline(.5, color='#444444', ls='--', lw=1)
        ax.set_xticks(np.arange(1-window,radius+1,2 if window>6 else 1))
        ax.set_xlim(.3-window,radius+.7); ax.set_ylim(0,1/window*1.25)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel('Month relative to t (observations through t available)')
        if window <= 6:
            for x,w in zip(offsets, weights):
                ax.text(x,w+.006,'1/12' if w<.1 else '1/6',ha='center',fontsize=10)
    axes[0].set_ylabel('Weight in trend estimate at t')
    fig.suptitle(f'{window}-point moving average: '+('SI k=6; all weights 1/13' if window==13 else 'actual statsmodels weights'), fontsize=15)
    fig.tight_layout()
    fig.savefig(directory/'fig1_decomposition_schematic.png'); plt.close(fig)

    def curve(ax, model, metric, label=None):
        d = summary[(summary.model==model)&(summary.metric==metric)].sort_values('lead')
        ax.plot(d.lead,d['mean'],marker='o',label=label or model,color=COLORS.get(model))
        ax.fill_between(d.lead,d.ci_low,d.ci_high,color=COLORS.get(model),alpha=.16)
        ax.set_xticks(range(1,7)); ax.set_xlabel('Lead (months)'); ax.grid(alpha=.15)
    fig, ax = plt.subplots(figsize=(8.6,5.4))
    ax.plot(range(1,7),REPORTED['R'],'k--s',label='Qin et al. (2022), reported')
    for m in ['SGRU-centered','SGRU-causal','SGRU-rolling']:
        curve(ax,m,'R')
    ax.set_ylabel('Pearson R'); ax.set_title(f'Monthly PDO forecast skill ({window}-point filter)')
    ax.legend(fontsize=9); ax.set_ylim(0,1)
    fig.text(.5,.01,'Shading: 95% seed-bootstrap CI of mean skill; not climate-sampling uncertainty.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(directory/'fig2_R_comparison.png'); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,4.7))
    for ax,metric in zip(axes,['RMSE','MAE']):
        for m in ['SGRU-centered','SGRU-causal','SGRU-rolling']:
            curve(ax,m,metric)
        ax.set_ylabel(metric+' (PDO index units)'); ax.set_title(metric); ax.legend(fontsize=9)
    fig.suptitle(f'Forecast errors: {window}-point filter, mean across random seeds')
    fig.tight_layout(); fig.savefig(directory/'fig3_error_comparison.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.8,5.1))
    for model,shift in [('SGRU-causal',-.05),('SGRU-rolling',.05)]:
        d = significance[(significance.comparison==model)&(significance.metric=='R')].sort_values('lead')
        ax.errorbar(d.lead+shift,d.delta_mean,
            yerr=[d.delta_mean-d.time_ci_low,d.time_ci_high-d.delta_mean],
            fmt='o-',capsize=5,color=COLORS[model],label='Centered minus '+model)
    ax.axhline(0,color='#555555',ls='--'); ax.set_xticks(range(1,7))
    ax.set_xlabel('Lead (months)'); ax.set_ylabel('Difference in Pearson R')
    ax.set_title(f'Skill difference: {window}-point filter, 95% time-block intervals')
    ax.legend(fontsize=9); ax.grid(alpha=.15)
    fig.text(.5,.01,'Circular 24-month blocks; paired origins across methods, seeds and leads.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(directory/'fig4_skill_difference.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.2))
    for m in ['Persistence','AR','GRU','SGRU-centered','SGRU-causal','SGRU-rolling']:
        curve(ax,m,'R')
    ax.set_ylabel('Pearson R'); ax.legend(ncol=2,fontsize=9);ax.set_title('Matched-origin baseline comparison')
    fig.tight_layout();fig.savefig(directory/'fig5_baselines.png');plt.close(fig)

def evaluate_all(directory, bootstrap_repetitions=2000):
    directory = Path(directory)
    config=json.loads((directory/'config.json').read_text())
    window=config.get('window',6)
    files = sorted((directory/'predictions').glob('seed_*.npz'))
    if not files:
        raise ValueError('No completed predictions found')
    runs = [dict(np.load(f)) for f in files]
    seeds = [int(f.stem.split('_')[-1]) for f in files]
    truth = runs[0]['truth']
    for run in runs:
        np.testing.assert_array_equal(truth,run['truth'])
        np.testing.assert_array_equal(runs[0]['origins'],run['origins'])
        for model in MODELS:
            assert np.isfinite(run[model]).all(), model
    predictions = {m:np.stack([run[m] for run in runs]) for m in MODELS}
    scores = {m:score(truth,predictions[m]) for m in MODELS}
    rows = []
    for model,values in scores.items():
        # Deterministic baselines have ONE realization, not 30 independent copies.
        indices = range(len(seeds)) if model.startswith('SGRU') or model=='GRU' else [0]
        for i in indices:
            for l in range(6):
                rows.append(dict(model=model,seed=seeds[i] if len(indices)>1 else (seeds[i] if model.startswith('SGRU') or model=='GRU' else -1),
                    lead=l+1,n_origins=len(truth),**dict(zip(METRICS,values[i,l]))))
    metrics = pd.DataFrame(rows);metrics.to_csv(directory/'metrics.csv',index=False)
    rng = np.random.default_rng(20220964)
    summary = []
    for model,values in scores.items():
        stochastic = model.startswith('SGRU') or model=='GRU'
        n = len(seeds) if stochastic else 1
        values = values[:n]
        boot = values[rng.integers(0,n,(10000,n))].mean(axis=1)
        for l in range(6):
            for j,metric in enumerate(METRICS):
                lo,hi=np.quantile(boot[:,l,j],[.025,.975])
                summary.append(dict(model=model,lead=l+1,metric=metric,n_seeds=n,
                    mean=values[:,l,j].mean(),std=values[:,l,j].std(ddof=1) if n>1 else 0.,
                    ci_low=lo,ci_high=hi,n_origins=len(truth)))
    summary=pd.DataFrame(summary);summary.to_csv(directory/'summary.csv',index=False)
    significance=[];block_sensitivity=[]
    for other in ['SGRU-causal','SGRU-rolling']:
        seed_stats=seed_inference(scores['SGRU-centered'],scores[other],rng)
        for block in [12,24,60]:
            print('Bootstrap',other,'block',block,flush=True)
            time_stats=block_inference(truth,predictions['SGRU-centered'],predictions[other],rng,
                                      block=block,repetitions=bootstrap_repetitions)
            time_stats['comparison']=other;block_sensitivity.append(time_stats)
            if block==24:
                merged=seed_stats.merge(time_stats,on=['lead','metric'],suffixes=('','_time'))
                merged=merged.drop(columns=['delta_mean_time'])
                significance.append(merged)
    significance=pd.concat(significance,ignore_index=True)
    significance.to_csv(directory/'significance.csv',index=False)
    pd.concat(block_sensitivity,ignore_index=True).to_csv(directory/'block_length_sensitivity.csv',index=False)
    table_a=summary[summary.model=='SGRU-centered'].copy()
    table_a['reported']=[REPORTED[m][l-1] for m,l in zip(table_a.metric,table_a.lead)]
    table_a['reproduced_minus_reported']=table_a['mean']-table_a.reported
    table_a.to_csv(directory/'table_A.csv',index=False)
    for name,other in [('B','SGRU-causal'),('C','SGRU-rolling')]:
        table=significance[significance.comparison==other].copy()
        for model,label in [('SGRU-centered','centered'),(other,'comparison')]:
            s=summary[summary.model==model][['lead','metric','mean','std']]
            table=table.merge(s.rename(columns={'mean':label+'_mean','std':label+'_std'}),on=['lead','metric'])
        table.to_csv(directory/f'table_{name}.csv',index=False)
    # Paper's August-2020 data cutoff, including its three dropped endpoint months.
    origin_dates=pd.to_datetime(runs[0]['origin_dates'])
    # August 2020 minus filter endpoint radius minus six forecast months.
    paper_last_origin=pd.Timestamp('2020-08-01')-pd.DateOffset(months=window//2+6)
    paper_mask=origin_dates<=paper_last_origin
    paper_rows=[]
    for model,pred in predictions.items():
        s=score(truth[paper_mask],pred[:,paper_mask])
        for l in range(6):
            for j,m in enumerate(METRICS):
                paper_rows.append(dict(model=model,lead=l+1,metric=m,mean=s[:,l,j].mean(),
                    std=s[:,l,j].std(ddof=1) if len(s)>1 else 0.,n_origins=int(paper_mask.sum())))
    pd.DataFrame(paper_rows).to_csv(directory/'paper_cutoff_sensitivity.csv',index=False)
    manifest=dict(n_seeds=len(seeds),seeds=seeds,n_origins=len(truth),window=window,
        seasonal_period=config['seasonal_period'],
        first_origin=str(runs[0]['origin_dates'][0]),last_origin=str(runs[0]['origin_dates'][-1]),
        first_lead1_target=str((origin_dates[0]+pd.offsets.MonthBegin()).date()),
        last_lead6_target=str((origin_dates[-1]+pd.offsets.MonthBegin(6)).date()),
        inference='Seed intervals conditional on fixed test period; separate time-block intervals.',
        primary_time_block=24,block_sensitivity=[12,24,60],bootstrap_repetitions=bootstrap_repetitions)
    (directory/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    figure_dir=ROOT/'figures' if directory.resolve()==(ROOT/'results').resolve() else directory/'figures'
    figures(summary,significance,figure_dir,window=window)
    write_report(directory,summary,significance,manifest)
    print('Evaluation complete:',directory,flush=True)

def write_report(directory,summary,significance,manifest):
    lines=['# Qin et al. (2022): monthly PDO reproducibility and causality audit','',
        f"Completed seeds: {manifest['n_seeds']}. Matched forecast origins: {manifest['n_origins']} "
        f"({manifest['first_origin']} through {manifest['last_origin']}).",'',
        'All scores refer to individual models averaged across seeds, not an ensemble forecast.', '',
        f"Filter window: {manifest['window']}; seasonal phases: {manifest['seasonal_period']}. "
        +('This is the primary literal-SI interpretation (k=6, m=13).' if manifest['window']==13 else 'This is a six-point implementation sensitivity, not the literal SI equation.'),'',
        '## Correlation and comparison with Table 1','',
        '| Lead | Qin reported | Centered mean ± SD | Causal mean ± SD | Rolling mean ± SD | GRU mean ± SD |',
        '|---:|---:|---:|---:|---:|---:|']
    for lead in range(1,7):
        cells=[]
        for model in ['SGRU-centered','SGRU-causal','SGRU-rolling','GRU']:
            r=summary[(summary.model==model)&(summary.metric=='R')&(summary.lead==lead)].iloc[0]
            cells.append(f'{r["mean"]:.3f} ± {r["std"]:.3f}')
        lines.append(f'| {lead} | {REPORTED["R"][lead-1]:.3f} | '+' | '.join(cells)+' |')
    lines+=['','## Centered minus causal skill','',
        'Positive ΔR = R(centered) − R(causal); positive error differences = error(causal) − error(centered).',
        'Intervals below resample shared 24-month blocks of forecast origins. Seed p-values are conditional on this test record.','',
        '| Lead | ΔR [95% time-block CI] | ΔRMSE | ΔMAE | Seed Wilcoxon Holm p |','|---:|---:|---:|---:|---:|']
    for l in range(1,7):
        d=significance[(significance.comparison=='SGRU-causal')&(significance.lead==l)].set_index('metric')
        r=d.loc['R']
        lines.append(f'| {l} | {r.delta_mean:.3f} [{r.time_ci_low:.3f}, {r.time_ci_high:.3f}] | '
                     f'{d.loc["RMSE","delta_mean"]:.3f} | {d.loc["MAE","delta_mean"]:.3f} | {r.wilcoxon_holm_p:.3g} |')
    lines+=['','## Scope of interpretation','',
        'The future-dependence of the centered trend is established exactly by impulse response and perturbation tests. '
        'Performance differences measure sensitivity to a change in preprocessing, including filter phase and frequency response; '
        'they do not identify an exact causal fraction of the published skill.', '',
        'SI embedded mathematics states m=2k+1 and monthly k=6, implying 13 centered points. '
        'Following the user’s clarification, the primary interpretation is 13 centered points and 12 calendar-month seasonal phases. '
        'Six-point experiments are retained as implementation sensitivities because the supplied original wrapper uses period=freq. '
        'Agreement of one interpretation with Table 1 is evidence of compatibility, not proof of the authors’ exact code.', '',
        'Learning rate 0.001, 100 epochs, RMSprop momentum 0.9 and min-max scaling follow the supplied local scripts, '
        'not an independently verified author release. The current NOAA index differs slightly from the supplied local snapshot. '
        'The paper dates its SST data through August 2020; the exact PDO terminal month is ambiguous. '
        'The primary requested PDO data block ends December 2020. '
        'paper_cutoff_sensitivity.csv restricts the evaluation accordingly without refitting.', '',
        'A/B use decomposition within separate train/test blocks and shared valid dates. The 60-month test-only input '
        f"and endpoint trimming mean the first scored target is {manifest['first_lead1_target']}, even though the test block begins January 1979. "
        f"The last six-month target is {manifest['last_lead6_target']}. No claim is made that every 1979–2020 month was scored.", '',
        'Experiment C refits preprocessing at each origin, then uses the frozen pre-1979 causal GRU. It is an expanding '
        'preprocessing experiment, not monthly neural-network retraining. C also changes the normalizer and seasonal estimate, '
        'so A/B is the more direct filter comparison.', '',
        'Baseline AR uses BIC-selected AR(p), p=1..60, and is not the SI ARIMA(6,0,5) implementation. '
        'SAR baselines use separate component AR models to test whether the centered advantage also occurs without a neural network.', '',
        'The NOAA input is a retrospectively produced index. C is causal conditional on this index record; '
        'it cannot establish genuine historical data-vintage availability or remove look-ahead in upstream EOF/index construction.', '',
        'See README.md and audit/method_audit.md for provenance, reproducibility commands and unresolved choices.']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--bootstrap-repetitions',type=int,default=2000)
    args=parser.parse_args();evaluate_all(args.results,args.bootstrap_repetitions)
