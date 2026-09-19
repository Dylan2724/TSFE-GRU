"""Read-only validation of the public layout, data, predictions and figure data."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.utilities import sha256
from src.metrics import score, METRICS
from tools.build_release import FAMILIES


def verify():
    paths = ['README.md','CITATION.cff','environment.yml','requirements.txt','.gitignore','.gitattributes',
             'data/README.md','data/provenance.json','data/pdo_snapshot.csv','data/checksums.txt',
             'figures/figure1.png','figures/figure1.pdf','figures/figure1_data.csv']
    paths += ['src/'+n+'.py' for n in ['__init__','decomposition','causal_filters','models','training',
                                      'forecasting','baselines','metrics','bootstrap','utilities']]
    paths += ['experiments/'+n+'.py' for n in ['run_primary_centered','run_primary_causal','run_plain_gru',
               'run_expanding_preprocessing','run_ewma_robustness','run_shorter_filter_sensitivity',
               'run_endpoint_intervention','run_baselines','run_all']]
    paths += [f'manuscript_tables/table_S{i}.csv' for i in range(1,10)]
    paths += ['results/'+n+'.csv' for n in ['summary','primary_correlations','primary_errors','block_bootstrap',
               'seed_tests','ewma_results','endpoint_intervention','shorter_filter_sensitivity','baselines']]
    for p in paths:
        assert (ROOT/p).is_file(), p
    assert (ROOT/'results/operational_dates').is_dir()
    expected = json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))['sha256']
    assert sha256(ROOT/'data/pdo_snapshot.csv') == expected == sha256(ROOT/'data/pdo_monthly.csv')
    y = pd.read_csv(ROOT/'data/pdo_snapshot.csv').pdo.to_numpy()
    for line in (ROOT/'data/checksums.txt').read_text(encoding='utf-8').splitlines():
        checksum, name = line.split('  ',1)
        assert sha256(ROOT/'data'/name) == checksum, name
    s = pd.read_csv(ROOT/'results/summary.csv')
    seed_counts = {}
    maximum_summary_error = 0.
    for model, (family,key,prefix) in FAMILIES.items():
        files = sorted((ROOT/'predictions'/model).glob('seed_*.npz'))
        assert len(files) == 30, model
        values = []
        for seed, path in enumerate(files):
            assert path.stem == f'seed_{seed:02d}'
            with np.load(path) as z, np.load(ROOT/family/'predictions'/path.name) as raw:
                assert z['y_pred'].shape == (421,6) and np.isfinite(z['y_pred']).all()
                np.testing.assert_array_equal(z['y_pred'], raw[key])
                np.testing.assert_array_equal(z['y_true'], raw['truth'])
                np.testing.assert_array_equal(z['origins'], raw['origins'])
                np.testing.assert_array_equal(z['y_true'], y[z['origins'][:,None]+np.arange(1,7)])
                values.append(score(z['y_true'], z['y_pred']))
            if model != 'expanding':
                ck = torch.load(ROOT/'checkpoints'/model/(path.stem+'.pt'), map_location='cpu', weights_only=True)
                old = torch.load(ROOT/family/'checkpoints'/(path.stem+'.pt'), map_location='cpu', weights_only=True)
                logs = json.loads((ROOT/family/'training'/(path.stem+'.json')).read_text(encoding='utf-8'))
                keys = {'raw':'GRU'} if model == 'plain_gru' else {c:prefix+c for c in ['T','S','R']}
                assert ck['model'] == model and ck['seed'] == seed
                for new, original in keys.items():
                    for k, tensor in old[original].items():
                        assert torch.equal(ck['state_dicts'][new][k], tensor)
                    assert ck['scalers'][new] == {k:logs[original][k] for k in ['low','span']}
        values = np.stack(values)
        reference = (pd.read_csv(ROOT/'results_ewma/summary.csv') if model=='ewma' else s[s.model==key])
        for l in range(6):
            for j,m in enumerate(METRICS):
                row = reference[(reference.lead==l+1) & (reference.metric==m)].iloc[0]
                for actual, saved in [(values[:,l,j].mean(),row['mean']), (values[:,l,j].std(ddof=1),row['std'])]:
                    maximum_summary_error = max(maximum_summary_error, abs(float(actual-saved)))
                    np.testing.assert_allclose(actual,saved,atol=5e-7,rtol=1e-6)
        seed_counts[model] = len(files)
    fig = pd.read_csv(ROOT/'figures/figure1_data.csv')
    a = fig[fig.panel=='a']
    assert len(a)==26 and a.model.nunique()==2
    for label, offsets in [('Qin et al. SI centered',range(-6,7)),('Causal trailing',range(-12,1))]:
        track = a[a.model==label]
        np.testing.assert_array_equal(track.offset, list(offsets))
        np.testing.assert_allclose(track.weight,1/13,atol=1e-15)
    for panel,metric in [('b','R'),('c','RMSE')]:
        for _,r in fig[(fig.panel==panel) & (fig.source=='30-seed reconstruction')].iterrows():
            ref = s[(s.model==r.model)&(s.lead==r.lead)&(s.metric==metric)].iloc[0]
            np.testing.assert_allclose([r['mean'],r['std']],[ref['mean'],ref['std']],atol=1e-14)
    published = pd.read_csv(ROOT/'data/qin_table1_reported.csv')
    for _,r in fig[fig.source=='Qin Table 1'].iterrows():
        ref = published[(published.model==r.model.removeprefix('Qin-reported-'))&(published.lead==r.lead)].iloc[0]
        assert r['mean']==ref[r.metric]
    b = pd.read_csv(ROOT/'results/table_B.csv').query("metric == 'R'").sort_values('lead')
    d = fig[fig.panel=='d'].sort_values('lead')
    np.testing.assert_allclose(d[['mean','ci_low','ci_high']], b[['delta_mean','time_ci_low','time_ci_high']],atol=1e-14)
    for i in range(1,10):
        assert len(pd.read_csv(ROOT/f'manuscript_tables/table_S{i}.csv'))>0
    return dict(status='PASS', prediction_seeds=seed_counts, checkpoint_files=120,
                maximum_summary_roundoff=maximum_summary_error,
                figure_panels=['a','b','c','d'], figure_a_equal_weight_points=26,
                citation_metadata='draft; repository authors not supplied')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',action='store_true',help='Also enforce immutable release checksums.')
    args = parser.parse_args()
    print(json.dumps(verify(),indent=2))
    if args.manifest:
        subprocess.run([sys.executable,str(ROOT/'tools/verify_snapshot.py')],check=True)
        for line in (ROOT/'verification/checksum_manifest.txt').read_text(encoding='utf-8').splitlines():
            expected, relative = line.split('  ',1)
            assert sha256(ROOT/relative)==expected, relative
        print('PASS: plain-text checksum manifest.')


if __name__ == '__main__':
    main()
