"""Replay both archived period-6 interpretations, or rerun their CPU training."""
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
from src.decomposition import prepare_data
from src.forecasting import forecast_paths
from src.metrics import score, METRICS
from src.utilities import initialize_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['replay','train'], default='replay')
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--output', type=Path, default=ROOT/'reproduction_runs/shorter_filter')
    args = parser.parse_args()
    if not 1 <= args.seeds <= 30 or args.epochs < 1:
        parser.error('Require 1–30 seeds and positive epochs.')
    out = initialize_run(args.output, dict(experiment='shorter_filter', mode=args.mode,
                        seeds=args.seeds, epochs=args.epochs if args.mode=='train' else None))
    torch.set_num_threads(1)
    common = prepare_data()['origins']
    records = []
    for family, season in [('results_window6',6), ('results_season12',12)]:
        if args.mode == 'train':
            subprocess.run([sys.executable, str(ROOT/'experiments/run_30_seeds.py'),
                '--seeds',str(args.seeds),'--epochs',str(args.epochs),'--workers','1',
                '--seasonal-period',str(season),'--skip-evaluation','--output',str(out/family)], check=True)
            continue
        d = prepare_data(window=6, seasonal_period=season)
        index = np.searchsorted(d['origins'], common)
        np.testing.assert_array_equal(d['origins'][index], common)
        for seed in range(args.seeds):
            name = f'seed_{seed:02d}'
            states = torch.load(ROOT/family/'checkpoints'/f'{name}.pt', map_location='cpu', weights_only=True)
            logs = json.loads((ROOT/family/'training'/f'{name}.json').read_text())
            with np.load(ROOT/family/'predictions'/f'{name}.npz') as ref:
                for model in ['centered','causal']:
                    checkpoint = dict(model=model, state_dicts={k: states[model+'_'+k] for k in ['T','S','R']},
                        scalers={k: logs[model+'_'+k] for k in ['T','S','R']})
                    # Replay the original batch shape before taking the shared-date
                    # subset; backend kernels can depend on batch dimensions.
                    history = np.stack([d[model][t-59:t+1] for t in d['origins']])
                    all_predictions, _ = forecast_paths(checkpoint, history)
                    np.testing.assert_allclose(all_predictions, ref['SGRU-'+model], atol=2e-6, rtol=1e-6)
                    pred = all_predictions[index]
                    values = score(d['truth'][index], pred)
                    records.extend(dict(family=family, model='SGRU-'+model, seed=seed, lead=l+1,
                                        metric=m, value=values[l,j], n_origins=len(common))
                                   for l in range(6) for j,m in enumerate(METRICS))
            print(family, name, flush=True)
    if records:
        pd.DataFrame(records).to_csv(out/'metrics_common_origins.csv', index=False)
    print('Completed shorter-filter', args.mode, 'on two seasonal interpretations.')


if __name__ == '__main__':
    main()
