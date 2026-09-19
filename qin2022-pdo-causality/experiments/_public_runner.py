"""Individual experiment entry points, with checkpoint replay or CPU retraining."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.decomposition import prepare_data
from src.causal_filters import ewma_components, origin_inputs
from src.forecasting import forecast_paths
from src.training import fit_path
from src.metrics import score, METRICS
from src.utilities import initialize_run, sha256


def main(model, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['replay', 'train'], default='replay',
                        help='Replay archived weights (default) or independently retrain on CPU.')
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--output', type=Path, default=ROOT/'reproduction_runs'/model)
    parser.add_argument('--weights-from', type=Path,
                        help='Run directory containing checkpoints; for expanding/endpoint only.')
    args = parser.parse_args(argv)
    if not 1 <= args.seeds <= 30 or args.epochs < 1:
        parser.error('Require 1–30 seeds and positive epochs.')
    if model in ['expanding', 'endpoint'] and args.mode == 'train':
        parser.error('No network retraining in this experiment. Use --weights-from for new weights.')
    if args.weights_from and model not in ['expanding', 'endpoint']:
        parser.error('--weights-from is only used by expanding and endpoint.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = prepare_data()
    origins, truth, y = d['origins'], d['truth'], d['y']
    base = {'expanding': 'causal', 'endpoint': 'centered'}.get(model, model)
    c = (y[:, None] if model == 'plain_gru' else
         ewma_components(y) if model == 'ewma' else d[base])
    lows = spans = None
    if model == 'expanding':
        histories, lows, spans, _ = origin_inputs(y, origins)
    elif model == 'endpoint':
        from fixed_model_intervention import history_at_origin
        histories = np.stack([history_at_origin(y[1500:t+1], d['pattern_centered'])
                              for t in origins])
    else:
        histories = np.stack([c[t-59:t+1] for t in origins])
    config = dict(model=model, mode=args.mode, seeds=args.seeds,
                  epochs=args.epochs if args.mode == 'train' else None,
                  weights_from=str(args.weights_from.resolve()) if args.weights_from else None,
                  data_sha256=sha256(ROOT/'data/pdo_snapshot.csv'),
                  window=13, seasonal_period=12, lag=60, horizon=6,
                  n_origins=len(origins), inference='score individual models before averaging seeds')
    out = initialize_run(args.output, config)
    for name in ['predictions', 'checkpoints', 'training']:
        (out/name).mkdir(exist_ok=True)
    records, replay_errors = [], []
    for seed in range(args.seeds):
        name = f'seed_{seed:02d}'
        if args.mode == 'train':
            states, scalers, losses = {}, {}, {}
            keys = ['raw'] if model == 'plain_gru' else ['T', 'S', 'R']
            for j, key in enumerate(keys):
                net, lo, span, loss = fit_path(c[:1500, j], d['targets'], seed*10+j,
                                              epochs=args.epochs)
                states[key], scalers[key], losses[key] = net.state_dict(), dict(low=lo, span=span), loss
            checkpoint = dict(model=model, seed=seed, state_dicts=states, scalers=scalers)
            torch.save(checkpoint, out/'checkpoints'/f'{name}.pt')
            (out/'training'/f'{name}.json').write_text(json.dumps(losses), encoding='utf-8')
        else:
            path = ((args.weights_from/'checkpoints') if args.weights_from else ROOT/'checkpoints'/base)/f'{name}.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['model'] != base or checkpoint['seed'] != seed:
                raise ValueError('Checkpoint model/seed mismatch.')
        pred, paths = forecast_paths(checkpoint, histories, lows, spans)
        if args.mode == 'replay' and not args.weights_from:
            reference_path = (ROOT/'results/fixed_model_intervention'/f'{name}.npz'
                              if model == 'endpoint' else ROOT/'predictions'/model/f'{name}.npz')
            with np.load(reference_path) as z:
                reference = z['prediction'] if model == 'endpoint' else z['y_pred']
                np.testing.assert_array_equal(origins, z['origins'])
                np.testing.assert_allclose(pred, reference, atol=2e-6, rtol=1e-6)
                replay_errors.append(float(np.max(np.abs(pred-reference))))
        np.savez_compressed(out/'predictions'/f'{name}.npz', y_pred=pred, y_true=truth,
                            origins=origins, origin_dates=d['dates'][origins].strftime('%Y-%m').to_numpy(dtype=str),
                            components=paths)
        values = score(truth, pred)
        records.extend(dict(seed=seed, lead=l+1, metric=m, value=float(values[l,j]))
                       for l in range(6) for j,m in enumerate(METRICS))
        print(model, args.mode, name, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out/'metrics.csv', index=False)
    frame.groupby(['lead','metric']).value.agg(['mean','std','count']).reset_index().to_csv(out/'summary.csv', index=False)
    report = dict(model=model, mode=args.mode, seeds=args.seeds, n_origins=len(origins),
                  max_checkpoint_replay_error=max(replay_errors) if replay_errors else None,
                  checkpoint_comparison='PASS' if replay_errors else 'not compared to archived training')
    (out/'verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)
