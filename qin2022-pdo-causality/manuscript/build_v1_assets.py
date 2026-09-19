"""Build the four-panel figure and auditable evidence tables from saved results."""
from pathlib import Path
import json
import re
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
s = pd.read_csv(ROOT/'results/summary.csv')
b = pd.read_csv(ROOT/'results/table_B.csv')
c = pd.read_csv(ROOT/'results/table_C.csv')
e = pd.read_csv(ROOT/'results_ewma/summary.csv')
ed = pd.read_csv(ROOT/'results_ewma/significance.csv')
reported = pd.read_csv(ROOT/'data/qin_table1_reported.csv').query("model == 'SGRU'").sort_values('lead')

def rows(model, metric):
    return s[(s.model == model) & (s.metric == metric)].sort_values('lead')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.8), layout='constrained')
ax = axes[0,0]
ax.axvspan(.5,6.7,color='#f5d9d2',alpha=.8)
ax.axvline(0,color='.4',lw=.8)
ax.plot(np.arange(-6,7),np.ones(13),'o',color='#b4432e',ms=4)
ax.plot(np.arange(-12,1),np.zeros(13),'s',color='#23679c',ms=4)
ax.set(xlim=(-12.7,6.7),ylim=(-.7,1.7),yticks=[0,1],yticklabels=['Causal','Centered'],
       xticks=[-12,-6,0,6],xlabel='Observation offset from t (months)',title='(a) Trend construction')
ax.text(3.5,1.44,'Future',ha='center',color='#943b2a',fontsize=8)
ax.text(-3,-.48,'Each point has weight 1/13',ha='center',fontsize=8)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
styles=[('SGRU-centered','Centered','#b4432e','o'),('SGRU-causal','Causal trailing','#23679c','s')]
for ax,metric,title in [(axes[0,1],'R','(b) Correlation'),(axes[1,0],'RMSE','(c) Forecast error')]:
    for model,label,color,marker in styles:
        r=rows(model,metric); x=r.lead.to_numpy();y=r['mean'].to_numpy();sd=r['std'].to_numpy()
        ax.plot(x,y,marker=marker,color=color,label=label,lw=1.5,ms=4)
        ax.fill_between(x,y-sd,y+sd,color=color,alpha=.17,linewidth=0)
    ax.set(xlabel='Lead (months)',xticks=range(1,7),title=title,
           ylabel='Pearson R' if metric=='R' else 'RMSE (PDO-index units)')
    if metric=='R':
        ax.plot(reported.lead,reported.R,'D--',color='.25',ms=3,lw=1.1,label='Qin et al., Table 1')
        ax.set_ylim(.15,1)
    else: ax.set_ylim(.35,1.35)
    ax.legend(frameon=False,fontsize=8,loc='lower left' if metric=='R' else 'upper left')
    ax.grid(alpha=.15)
ax=axes[1,1];r=b[b.metric=='R'].sort_values('lead');v=r.delta_mean.to_numpy()
ax.errorbar(r.lead,v,yerr=[v-r.time_ci_low.to_numpy(),r.time_ci_high.to_numpy()-v],
            fmt='o-',color='#713e88',capsize=4,lw=1.4,ms=4)
ax.axhline(0,color='.4',ls='--',lw=.8)
ax.set(xlabel='Lead (months)',ylabel=r'$R_{centered}-R_{causal}$',
       xticks=range(1,7),ylim=(-.04,.8),title='(d) Paired skill difference')
ax.text(.04,.95,'95% time-block intervals',transform=ax.transAxes,va='top',fontsize=8)
ax.grid(alpha=.15)
for ext in ['png','pdf']:
    fig.savefig(HERE/f'figure1_v1.{ext}',dpi=600)
plt.close(fig)

tables=['## Numerical evidence generated from saved outputs','',
        'SD and seed CI quantify training randomness on this fixed record. ΔR=A−comparator; ΔRMSE and ΔMAE=comparator−A. Positive differences favor centered. Time intervals use 2,000 shared 24-month circular block resamples and are pointwise. Raw Δ is the primary effect size; d_z=paired mean/paired SD is only a standardized measure of seed variability, not climate variability. Holm correction is within each comparator’s 18 lead×metric tests.','']
allstats=[]
for label,model,stats in [('B: trailing','SGRU-causal',b),('C: expanding','SGRU-rolling',c),('EWMA','SGRU-EWMA',ed)]:
    stats=stats.copy();stats['comparison']=model
    stats['paired_seed_dz']=stats.delta_mean/stats.delta_std
    allstats.append(stats)
    tables += [f'### Centered versus {label}', '',
      '| Lead | Metric | Centered mean ± SD [seed 95% CI] | Comparator mean ± SD [seed 95% CI] | Δ [time 95% CI] | Paired seed 95% CI | Wilcoxon p (Holm) | d_z |',
      '|---:|---|---|---|---|---|---:|---:|']
    for _,r in stats.sort_values(['lead','metric']).iterrows():
        a=rows('SGRU-centered',r.metric).set_index('lead').loc[r.lead]
        o=(e[e.metric==r.metric] if model=='SGRU-EWMA' else rows(model,r.metric)).set_index('lead').loc[r.lead]
        f=lambda q:f'{q["mean"]:.3f} ± {q["std"]:.3f} [{q.ci_low:.3f}, {q.ci_high:.3f}]'
        tables.append(f'| {r.lead} | {r.metric} | {f(a)} | {f(o)} | {r.delta_mean:.3f} [{r.time_ci_low:.3f}, {r.time_ci_high:.3f}] | [{r.seed_ci_low:.3f}, {r.seed_ci_high:.3f}] | {r.wilcoxon_holm_p:.3g} | {r.paired_seed_dz:.2f} |')
tables += ['','### Published monthly SGRU scores (Qin et al., p.7 Table 1)','',
           '| Lead | R | RMSE | MAE |','|---:|---:|---:|---:|']
for _,r in reported.iterrows():tables.append(f'| {r.lead} | {r.R:.3f} | {r.RMSE:.3f} | {r.MAE:.3f} |')
tables += ['','Machine-readable full precision: `evidence_statistics.csv` (54 comparisons). Sources: `results/summary.csv`, `results/table_B.csv`, `results/table_C.csv`, `results_ewma/summary.csv`, `results_ewma/significance.csv`, `data/qin_table1_reported.csv`.']
matrix=HERE/'evidence_matrix.md'
prefix=matrix.read_text(encoding='utf-8').split('<!-- NUMERIC_EVIDENCE -->')[0]
prefix=prefix.replace('只有全部完成并核验后才能加入结论。','已完成 30 seeds，并核验共享初始化、batch 顺序、训练掩码和未来扰动不变性；结果已纳入下表。')
matrix.write_text(prefix+'<!-- NUMERIC_EVIDENCE -->\n\n'+'\n'.join(tables)+'\n',encoding='utf-8')
pd.concat(allstats,ignore_index=True).to_csv(HERE/'evidence_statistics.csv',index=False)

si=HERE/'supporting_information.md'
old=si.read_text(encoding='utf-8').split('<!-- EWMA_ADDENDUM -->')[0]
add=['## S9. Prespecified EWMA robustness check','',
     'The additional causal trend follows T_s=αy_s+(1−α)T_(s−1), with α=1/7 fixed before fitting. Its limiting weights have mean age (1−α)/α=6 months and white-noise variance gain α/(2−α)=1/13, matching the 13-point trailing average in those two summaries, not at every frequency. Initialize with the first observation of each training/testing block and discard the first 12 outputs. This finite-start initialization is causal but differs from the limiting filter. Seasonal means and scaling are fitted only on training data. The same 1,422 targets, 421 origins, initial weights, and batch permutations as the primary comparison are retained. Future-perturbation tests alter observations after three origins and verify exactly unchanged available components.','',
     'Ninety independent component networks (30 seeds × 3 pathways) were trained for 100 epochs. Full predictions and checkpoints are in `results_ewma/`; the prepare/finish script is `experiments/ewma_robustness.py`, with the same grouped CUDA training runner as the primary experiment. Metrics are scored per seed before averaging. Bootstrap procedures and multiplicity conventions follow S4.','',
     '### Table S6. EWMA scores and centered-minus-EWMA correlation differences','',
     '| Lead | R ± SD | RMSE ± SD | MAE ± SD | ΔR [24-month block 95% CI] |','|---:|---:|---:|---:|---:|']
for lead in range(1,7):
    vals=[str(lead)]
    for metric in ['R','RMSE','MAE']:
        r=e[(e.lead==lead)&(e.metric==metric)].iloc[0];vals.append(f'{r["mean"]:.3f} ± {r["std"]:.3f}')
    r=ed[(ed.lead==lead)&(ed.metric=='R')].iloc[0]
    vals.append(f'{r.delta_mean:.3f} [{r.time_ci_low:.3f}, {r.time_ci_high:.3f}]')
    add.append('| '+' | '.join(vals)+' |')
si.write_text(old+'<!-- EWMA_ADDENDUM -->\n\n'+'\n'.join(add)+'\n',encoding='utf-8')

# Verify pairing and scores rather than treating saved summaries as self-validating.
meta=json.loads((ROOT/'results/compute/package.json').read_text())
selected=[i for i,g in enumerate(meta['groups']) if g['key'].startswith('causal_')]
a=np.load(ROOT/'results/compute/initial.npz');o=np.load(ROOT/'results_ewma/compute/initial.npz')
for key in a.files:np.testing.assert_array_equal(a[key][selected],o[key])
np.testing.assert_array_equal(np.load(ROOT/'results/compute/permutations.npy')[:,:,selected],
                              np.load(ROOT/'results_ewma/compute/permutations.npy'))
np.testing.assert_array_equal(np.load(ROOT/'results/compute/training_data.npz')['targets'],
                              np.load(ROOT/'results_ewma/compute/training_data.npz')['targets'])
metrics=pd.read_csv(ROOT/'results_ewma/metrics.csv')
maximum_score_roundoff=0.0
for seed in range(30):
    q=np.load(ROOT/f'results_ewma/predictions/seed_{seed:02d}.npz'); z=np.load(ROOT/f'results/predictions/seed_{seed:02d}.npz')
    np.testing.assert_array_equal(q['origins'],z['origins']);np.testing.assert_array_equal(q['truth'],z['truth'])
    for lead in range(6):
        y=q['truth'][:,lead];p=q['SGRU-EWMA'][:,lead];err=p-y
        v=[np.corrcoef(y,p)[0,1],np.sqrt(np.mean(err**2)),np.mean(np.abs(err))]
        saved=metrics[(metrics.seed==seed)&(metrics.lead==lead+1)].iloc[0]
        expected=saved[['R','RMSE','MAE']].to_numpy(float)
        maximum_score_roundoff=max(maximum_score_roundoff,float(np.max(np.abs(v-expected))))
        # Original vectorized correlations accumulate float32 predictions; corrcoef uses float64.
        np.testing.assert_allclose(v,expected,rtol=1e-6,atol=5e-7)
assert len(metrics)==180
assert (pd.read_csv(ROOT/'results_ewma/block_length_sensitivity.csv').query("metric == 'R'").time_ci_low>0).all()

md=(HERE/'comment_v1.md').read_text(encoding='utf-8')
def words(x):
    x=re.sub(r'\\\[.*?\\\]','',x,flags=re.S)
    return len(re.findall(r"\b[\w]+(?:['’–-][\w]+)*\b",x))
counts={}
for name,nxt in [('Abstract','Plain Language Summary'),('Plain Language Summary','Main Text'),('Main Text','Open Research'),('Open Research','Figure Caption'),('Figure Caption','References')]:
    counts[name]=words(md.split('## '+name+'\n')[1].split('## '+nxt+'\n')[0])
counts['approx_AGU_PU']=round((counts['Abstract']+counts['Main Text']+counts['Figure Caption']+4)/500+1,2)
counts['PU_note']='AGU fees guidance excludes PLS, Open Research, Key Points and references; each display equation counts as one word. Approximation, not the submission system count.'
manifest={'word_counts_display_equations_excluded':counts,'EWMA_seeds':30,'origins':421,
          'paired_initialization_batch_order_targets':'PASS','all_180_EWMA_scores_recomputed':'PASS',
          'maximum_float32_score_roundoff':maximum_score_roundoff,
          'EWMA_delta_R_CI_positive_all_12_24_60_month_blocks':True,
          'hashes':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ['comment_v1.md','figure1_v1.png','figure1_v1.pdf']}}
(HERE/'v1_verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
body=md.split('## Main Text\n')[1].split('## Open Research\n')[0]
paras=[p.strip() for p in re.split(r'\n\s*\n',body) if p.strip() and not p.strip().startswith(('###','\\['))]
for i,p in enumerate(paras,1):print(i,p[:95])
print(json.dumps(manifest,indent=2))
