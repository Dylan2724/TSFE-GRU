"""Build portable views of archived artifacts without fitting any new model."""
import argparse
import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.utilities import sha256

FAMILIES = {'centered': ('results', 'SGRU-centered', 'centered_'),
            'causal': ('results', 'SGRU-causal', 'causal_'),
            'plain_gru': ('results', 'GRU', None),
            'expanding': ('results', 'SGRU-rolling', None),
            'ewma': ('results_ewma', 'SGRU-EWMA', 'causal_')}


def csv(frame, relative):
    path = ROOT/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator='\n')


def export_models():
    mapping = []
    for model, (family, key, prefix) in FAMILIES.items():
        (ROOT/'predictions'/model).mkdir(parents=True, exist_ok=True)
        if model != 'expanding':
            (ROOT/'checkpoints'/model).mkdir(parents=True, exist_ok=True)
        for seed in range(30):
            name = f'seed_{seed:02d}'
            source = ROOT/family/'predictions'/f'{name}.npz'
            with np.load(source) as z:
                payload = dict(y_pred=z[key], y_true=z['truth'], origins=z['origins'],
                               origin_dates=z['origin_dates'])
                if model in ['centered','causal']:
                    payload['components'] = z['components-'+model]
                target = ROOT/'predictions'/model/f'{name}.npz'
                if target.exists():
                    with np.load(target) as old:
                        assert set(old.files) == set(payload)
                        for k, value in payload.items():
                            np.testing.assert_array_equal(old[k], value)
                else:
                    np.savez_compressed(target, **payload)
            mapping.append(dict(output=str(target.relative_to(ROOT)).replace('\\','/'),
                                source=str(source.relative_to(ROOT)).replace('\\','/'), source_key=key))
            if model == 'expanding':
                continue
            original = torch.load(ROOT/family/'checkpoints'/f'{name}.pt', map_location='cpu', weights_only=True)
            log = json.loads((ROOT/family/'training'/f'{name}.json').read_text())
            keys = {'raw': 'GRU'} if model == 'plain_gru' else {c: prefix+c for c in ['T','S','R']}
            checkpoint = dict(model=model, seed=seed,
                state_dicts={c: original[k] for c,k in keys.items()},
                scalers={c: {v: float(log[k][v]) for v in ['low','span']} for c,k in keys.items()})
            target = ROOT/'checkpoints'/model/f'{name}.pt'
            if target.exists():
                old = torch.load(target, map_location='cpu', weights_only=True)
                assert old['scalers'] == checkpoint['scalers'] and old['model'] == model and old['seed'] == seed
                for c in keys:
                    for k, value in checkpoint['state_dicts'][c].items():
                        assert torch.equal(old['state_dicts'][c][k], value)
            else:
                torch.save(checkpoint, target)
    (ROOT/'verification/artifact_mapping.json').write_text(json.dumps(mapping, indent=2)+'\n', encoding='utf-8')


def tables():
    s = pd.read_csv(ROOT/'results/summary.csv')
    b = pd.read_csv(ROOT/'results/table_B.csv')
    e = pd.read_csv(ROOT/'results_ewma/summary.csv')
    ed = pd.read_csv(ROOT/'results_ewma/significance.csv')
    q = pd.read_csv(ROOT/'data/qin_table1_reported.csv')
    blocks = pd.read_csv(ROOT/'results/block_length_sensitivity.csv')
    seeds = pd.read_csv(ROOT/'results/significance.csv')
    short = pd.read_csv(ROOT/'results/interpretations/summary_common_origins.csv')
    endpoint = pd.read_csv(ROOT/'results/fixed_model_intervention/metrics.csv')
    arima = pd.read_csv(ROOT/'results/arima_paper_baseline/metrics.csv').melt(
        id_vars=['model','lead','n_origins'], value_vars=['R','RMSE','MAE'], var_name='metric', value_name='mean')
    arima['std'], arima['n_seeds'] = 0., 1
    baselines = pd.concat([s[s.model.isin(['Persistence','AR','GRU','SAR-centered','SAR-causal'])], arima], ignore_index=True)
    primary = s[s.model.isin(['SGRU-centered','SGRU-causal','SGRU-rolling','GRU'])]
    csv(primary[primary.metric=='R'], 'results/primary_correlations.csv')
    csv(primary[primary.metric.isin(['RMSE','MAE'])], 'results/primary_errors.csv')
    csv(blocks, 'results/block_bootstrap.csv')
    csv(seeds[[c for c in seeds if not c.startswith(('time_','bootstrap_','block_'))]], 'results/seed_tests.csv')
    csv(e.merge(ed, on=['lead','metric'], suffixes=('','_comparison')), 'results/ewma_results.csv')
    endpoint_summary = endpoint.melt(id_vars=['seed','lead','n_origins'], value_vars=['R','RMSE','MAE'], var_name='metric').groupby(['lead','metric']).value.agg(['mean','std','count']).reset_index()
    csv(endpoint_summary, 'results/endpoint_intervention.csv')
    csv(short, 'results/shorter_filter_sensitivity.csv')
    csv(baselines, 'results/baselines.csv')
    shutil.copytree(ROOT/'results/operational', ROOT/'results/operational_dates', dirs_exist_ok=True)
    # Numeric, tidy tables retain full precision, unlike formatted manuscript cells.
    t1 = primary[primary.metric=='R'].copy()
    qr = q[q.model=='SGRU'][['lead','R']].rename(columns={'R':'mean'})
    qr['model'], qr['metric'], qr['source'] = 'Qin-reported-SGRU', 'R', 'Qin Table 1'
    t1['source'] = '30-seed reconstruction, 421 matched origins'
    csv(pd.concat([t1,qr], ignore_index=True), 'manuscript_tables/table_S1.csv')
    csv(b, 'manuscript_tables/table_S2.csv')
    csv(short[(short.model=='SGRU-centered') & (short.metric=='R')], 'manuscript_tables/table_S3.csv')
    csv(primary[(primary.model!='GRU') & (primary.metric!='R')], 'manuscript_tables/table_S4.csv')
    csv(baselines[(baselines.model!='GRU') & (baselines.metric=='R')], 'manuscript_tables/table_S5.csv')
    csv(e.merge(ed, on=['lead','metric'], suffixes=('','_comparison')), 'manuscript_tables/table_S6.csv')
    csv(blocks[(blocks.comparison=='SGRU-causal') & (blocks.metric=='R')], 'manuscript_tables/table_S7.csv')
    csv(seeds[seeds.comparison=='SGRU-causal'][[c for c in seeds if not c.startswith(('time_','bootstrap_','block_'))]], 'manuscript_tables/table_S8.csv')
    t9 = endpoint_summary[endpoint_summary.metric=='R'].merge(
        s[(s.model=='SGRU-centered') & (s.metric=='R')][['lead','mean','std']],
        on='lead', suffixes=('_endpoint','_centered'))
    csv(t9, 'manuscript_tables/table_S9.csv')
    # Every marker and interval appearing in Figure 1 is included here.
    fig = []
    for label, offsets in [('Qin et al. SI centered',range(-6,7)), ('Causal trailing',range(-12,1))]:
        fig.extend(dict(panel='a', model=label, offset=t, weight=1/13,
                        future_information_used=t>0, source='filter definition') for t in offsets)
    for panel, metric in [('b','R'),('c','RMSE')]:
        for _, r in s[(s.model.isin(['SGRU-centered','SGRU-causal','GRU'])) & (s.metric==metric)].iterrows():
            fig.append(dict(panel=panel, model=r.model, lead=int(r.lead), metric=metric,
                            mean=r['mean'], std=r['std'], source='30-seed reconstruction'))
        for _, r in q[q.model.isin(['SGRU','GRU'] if panel=='b' else ['GRU'])].iterrows():
            fig.append(dict(panel=panel, model='Qin-reported-'+r.model, lead=int(r.lead), metric=metric,
                            mean=r[metric], source='Qin Table 1'))
    for _, r in b[b.metric=='R'].iterrows():
        fig.append(dict(panel='d', model='centered-minus-causal', lead=int(r.lead), metric='delta_R',
                        mean=r.delta_mean, ci_low=r.time_ci_low, ci_high=r.time_ci_high,
                        source='paired circular 24-month block bootstrap'))
    csv(pd.DataFrame(fig), 'figures/figure1_data.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    (ROOT/'verification').mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'data/pdo_monthly.csv', ROOT/'data/pdo_snapshot.csv')
    assert sha256(ROOT/'data/pdo_snapshot.csv') == json.loads((ROOT/'data/provenance.json').read_text())['sha256']
    if not args.tables_only:
        export_models()
    tables()
    paths = ['pdo_snapshot.csv','pdo_monthly.csv','ersst.v5.pdo.snapshot.dat','qin_table1_reported.csv','provenance.json']
    (ROOT/'data/checksums.txt').write_text(''.join(f'{sha256(ROOT/"data"/n)}  {n}\n' for n in paths), encoding='utf-8')
    print('Built release tables, Figure 1 data, frozen data alias, and artifact views.' if not args.tables_only else 'Built tables and Figure 1 data.')


if __name__ == '__main__':
    main()
