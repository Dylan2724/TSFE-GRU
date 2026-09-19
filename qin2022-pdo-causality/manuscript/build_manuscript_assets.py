"""Generate manuscript displays from completed results, without retraining."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
summary = pd.read_csv(ROOT / 'results/summary.csv')
delta = pd.read_csv(ROOT / 'results/table_B.csv')
reported = pd.read_csv(ROOT / 'data/qin_table1_reported.csv')
common = pd.read_csv(ROOT / 'results/interpretations/summary_common_origins.csv')

def rows(model, metric):
    return summary[(summary.model == model) & (summary.metric == metric)].sort_values('lead')

models = ['SGRU-centered', 'SGRU-causal', 'SGRU-rolling']
assert all(len(rows(m, 'R')) == 6 for m in models)
assert (delta.n_seeds == 30).all()
assert (summary.n_origins == 421).all()

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7),
                         gridspec_kw={'width_ratios': [1, 1.3, 1]},
                         layout='constrained')
ax = axes[0]
ax.axvspan(.5, 6.5, color='#f5d9d2', alpha=.65)
ax.axvline(0, color='.3', lw=.8)
ax.plot(np.arange(-6, 7), np.ones(13), 'o', color='#b4432e', ms=5)
ax.plot(np.arange(-12, 1), np.zeros(13), 's', color='#23679c', ms=5)
ax.set(xlim=(-12.7, 6.7), ylim=(-.7, 1.7), yticks=[0, 1],
       yticklabels=['Trailing', 'Centered'], xticks=[-12, -6, 0, 6],
       xlabel='Observation offset (months)', title='(a) Trend inputs')
ax.text(3.4, 1.43, 'Future', ha='center', color='#943b2a', fontsize=8)
ax.text(-5, -.46, 'Each point has weight 1/13', ha='center', fontsize=8)
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)

ax = axes[1]
styles = [('SGRU-centered', 'Centered', '#b4432e', 'o'),
          ('SGRU-causal', 'Trailing', '#23679c', 's'),
          ('SGRU-rolling', 'Expanding', '#39834d', '^')]
for model, label, color, marker in styles:
    a = rows(model, 'R')
    x, y, sd = a.lead.to_numpy(), a['mean'].to_numpy(), a['std'].to_numpy()
    ax.plot(x, y, marker=marker, color=color, label=label, lw=1.5, ms=4)
    ax.fill_between(x, y-sd, y+sd, color=color, alpha=.13, linewidth=0)
# The CSV was verified against the supplied Table 1; no error bars were supplied.
qin_r = reported[reported.model == 'SGRU'].sort_values('lead').R.to_numpy()
assert len(qin_r) == 6
ax.plot(range(1, 7), qin_r, 'D--', color='.25', label='Qin et al., Table 1', ms=3, lw=1.2)
ax.set(xlabel='Lead (months)', ylabel='Correlation, R', xticks=range(1, 7),
       ylim=(.15, 1), title='(b) Reconstructed skill')
ax.legend(frameon=False, fontsize=8, loc='lower left')
ax.grid(alpha=.15)

ax = axes[2]
d = delta[delta.metric == 'R'].sort_values('lead')
v = d.delta_mean.to_numpy()
err = np.vstack([v-d.time_ci_low.to_numpy(), d.time_ci_high.to_numpy()-v])
ax.errorbar(d.lead, v, yerr=err, fmt='o-', color='#713e88', lw=1.4, capsize=4, ms=4)
ax.axhline(0, color='.4', lw=.8, ls='--')
ax.set(xlabel='Lead (months)', ylabel=r'$R_{centered}-R_{causal}$',
       xticks=range(1, 7), ylim=(-.035, .8), title='(c) Paired skill difference')
ax.grid(alpha=.15)
for suffix in ['png', 'pdf']:
    fig.savefig(HERE / f'figure1_comment.{suffix}', dpi=350)
plt.close(fig)

tables = ['## S8. Numerical results', '',
          'Tables below are generated directly from the completed result files. ± denotes the sample standard deviation across 30 seeds; block intervals refer to time resampling, not seed variability.', '',
          '### Table S1. Primary correlations on 421 matched origins', '',
          '| Lead | Qin reported | Centered | Causal | Expanding | Plain GRU |',
          '|---:|---:|---:|---:|---:|---:|']
for lead in range(1, 7):
    cells = [str(lead), f'{qin_r[lead-1]:.3f}']
    for model in models + ['GRU']:
        row = rows(model, 'R').set_index('lead').loc[lead]
        cells.append(f'{row["mean"]:.3f} ± {row["std"]:.3f}')
    tables.append('| ' + ' | '.join(cells) + ' |')
tables += ['', '### Table S2. Centered–causal differences and 95% time-block intervals', '',
           'Intervals use 24-month blocks. Error differences are causal minus centered.', '',
           '| Lead | ΔR [95% CI] | ΔRMSE [95% CI] | ΔMAE [95% CI] |',
           '|---:|---:|---:|---:|']
for lead in range(1, 7):
    cells = [str(lead)]
    for metric in ['R', 'RMSE', 'MAE']:
        a = delta[(delta.lead == lead) & (delta.metric == metric)].iloc[0]
        cells.append(f'{a.delta_mean:.3f} [{a.time_ci_low:.3f}, {a.time_ci_high:.3f}]')
    tables.append('| ' + ' | '.join(cells) + ' |')
tables += ['', '### Table S3. Filter interpretations: centered R on 421 common testing origins', '',
           '| Lead | Literal SI: m=13, S=12 | period=6, S=6 | period=6, S=12 |',
           '|---:|---:|---:|---:|']
families = list(common.family.unique())
families.sort(key=lambda x: 0 if '13' in x else (2 if '12' in x else 1))
for lead in range(1, 7):
    cells = [str(lead)]
    for family in families:
        a = common[(common.family == family) & (common.model == 'SGRU-centered')
                   & (common.metric == 'R') & (common.lead == lead)].iloc[0]
        cells.append(f'{a["mean"]:.3f} ± {a["std"]:.3f}')
    tables.append('| ' + ' | '.join(cells) + ' |')
tables += ['', '### Table S4. Primary absolute errors', '',
           '| Lead | Model | RMSE ± SD | MAE ± SD |', '|---:|---|---:|---:|']
for lead in range(1, 7):
    for model in models:
        cells = [str(lead), model]
        for metric in ['RMSE', 'MAE']:
            a = rows(model, metric).set_index('lead').loc[lead]
            cells.append(f'{a["mean"]:.3f} ± {a["std"]:.3f}')
        tables.append('| ' + ' | '.join(cells) + ' |')
tables += ['', '### Table S5. Baseline correlations on the primary common origins', '',
           '| Lead | Persistence | AR | ARIMA(6,0,5) | SAR-centered | SAR-causal |',
           '|---:|---:|---:|---:|---:|---:|']
arima = pd.read_csv(ROOT / 'results/arima_paper_baseline/metrics.csv').set_index('lead')
for lead in range(1, 7):
    cells = [str(lead)]
    for model in ['Persistence', 'AR', 'ARIMA', 'SAR-centered', 'SAR-causal']:
        value = arima.loc[lead, 'R'] if model == 'ARIMA' else rows(model, 'R').set_index('lead').loc[lead, 'mean']
        cells.append(f'{value:.3f}')
    tables.append('| ' + ' | '.join(cells) + ' |')
si = HERE / 'supporting_information.md'
prefix = si.read_text(encoding='utf-8').split('<!-- GENERATED_TABLES -->')[0]
si.write_text(prefix + '<!-- GENERATED_TABLES -->\n\n' + '\n'.join(tables) + '\n', encoding='utf-8')

text = (HERE / 'comment_qin2022.md').read_text(encoding='utf-8')
def section(name, next_name):
    return text.split('## '+name+'\n', 1)[1].split('## '+next_name+'\n', 1)[0]
def wordcount(value):
    value = re.sub(r'\[[^\]]*\]\([^)]*\)', '', value)
    return len(re.findall(r"\b[\w]+(?:['’–-][\w]+)*\b", value))
counts = {k: wordcount(section(k, nxt)) for k, nxt in [
    ('Abstract', 'Plain Language Summary'), ('Plain Language Summary', 'Main Text'),
    ('Main Text', 'Open Research'), ('Open Research', 'Figure Caption'),
    ('Figure Caption', 'References')]}
keypoints = section('Key Points', 'Abstract').strip().splitlines()
counts['key_point_characters'] = [len(x[2:]) for x in keypoints if x.startswith('- ')]
counts['approximate_PU_including_PLS_and_equation_tokens'] = sum(v for v in counts.values() if isinstance(v, int))/500 + 1
counts['note'] = 'Conservative token-based estimate, not the publisher word counter. One figure, no main-text table.'
assert counts['Abstract'] <= 150
assert all(n <= 140 for n in counts['key_point_characters'])
# Audit the prominent rounded numeric claims in the manuscript against source files.
claims = []
for lead in [1, 3, 6]:
    for model in ['SGRU-centered', 'SGRU-causal']:
        value = rows(model, 'R').set_index('lead').loc[lead, 'mean']
        claims.append((f'{model} R lead {lead}', value, f'{value:.3f}', 'results/summary.csv'))
    a = delta[(delta.metric == 'R') & (delta.lead == lead)].iloc[0]
    for column in ['delta_mean', 'time_ci_low', 'time_ci_high']:
        value = a[column]
        claims.append((f'R {column} lead {lead}', value, f'{value:.3f}', 'results/table_B.csv'))
fixed = pd.read_csv(ROOT / 'results/fixed_model_intervention/metrics.csv')
value = fixed.loc[fixed.lead == 6, 'R'].mean()
claims.append(('Fixed-model intervention R lead 6', value, f'{value:.3f}',
               'results/fixed_model_intervention/metrics.csv'))
for metric in ['RMSE', 'MAE']:
    value = delta[(delta.metric == metric) & (delta.lead == 6)].iloc[0].delta_mean
    claims.append((f'{metric} difference lead 6', value, f'{value:.3f}', 'results/table_B.csv'))
for name, value, rounded, source in claims:
    assert rounded in text, f'Missing rounded claim: {name} = {rounded}'
pd.DataFrame(claims, columns=['claim', 'value', 'rounded_in_text', 'source']).to_csv(
    HERE / 'claim_checks.csv', index=False)
counts['rounded_claims_checked'] = len(claims)
(HERE / 'manuscript_checks.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')
print(json.dumps(counts, indent=2))
