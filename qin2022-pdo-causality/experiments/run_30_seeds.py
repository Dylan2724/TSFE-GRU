"""Resumable, paired experiments. Run from any working directory."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import scipy
import statsmodels
from src.download_pdo import load_data, sha256
from src.decomposition_centered import decompose as centered
from src.decomposition_causal import decompose as causal
from src.decomposition_rolling import origin_inputs
from src.train import fit_path
from src.model_sgru import recursive_forecast
from src.baselines import persistence, fit_ar, predict_ar

def prepare(config):
    dates, y = load_data(config['end'])
    split, lag, horizon = 1500, 60, 6
    a, _ = centered(y, seasonal_period=config['seasonal_period'])
    b, _ = causal(y, seasonal_period=config['seasonal_period'])
    # Matched targets: no dropped endpoints or split changes between models.
    train_targets = np.array([t for t in range(lag, split)
        if np.isfinite(a[t-lag:t+1]).all() and np.isfinite(b[t-lag:t+1]).all()])
    origins = np.array([t for t in range(split+lag-1, len(y)-horizon)
        if np.isfinite(a[t-lag+1:t+1]).all() and np.isfinite(b[t-lag+1:t+1]).all()
        and np.isfinite(a[t+1:t+horizon+1]).all()])
    histories = {name: np.stack([c[t-lag+1:t+1] for t in origins])
                 for name, c in [('centered', a), ('causal', b)]}
    rolling, lo, span, pattern = origin_inputs(y, origins, seasonal_period=config['seasonal_period'])
    truth = np.stack([y[t+1:t+horizon+1] for t in origins])
    return dates, y, a, b, train_targets, origins, histories, rolling, lo, span, truth, pattern

def run_seed(seed, config, output):
    torch.set_num_threads(1)
    output = Path(output)
    target = output/'predictions'/f'seed_{seed:02d}.npz'
    if target.exists():
        return dict(seed=seed, resumed=True)
    start = time.time()
    dates, y, a, b, targets, origins, histories, rolling, rlo, rspan, truth, pattern = prepare(config)
    predictions, log, checkpoints = {}, {}, {}
    # Each component has a distinct seed, paired across centered and causal.
    for name, comp in [('centered', a), ('causal', b)]:
        paths, rolling_paths = [], []
        for j, component in enumerate(['T', 'S', 'R']):
            net, lo, span, losses = fit_path(comp[:1500, j], targets,
                seed=seed*10+j, epochs=config['epochs'], momentum=config['momentum'])
            pred = recursive_forecast(net, (histories[name][:, :, j]-lo)*2/span-1)
            paths.append((pred+1)*span/2+lo)
            if name == 'causal':
                normalized = (rolling[:, :, j]-rlo[:, j, None])*2/rspan[:, j, None]-1
                rp = recursive_forecast(net, normalized)
                rolling_paths.append((rp+1)*rspan[:, j, None]/2+rlo[:, j, None])
            key = name+'_'+component
            log[key] = dict(losses=losses, low=lo, span=span)
            checkpoints[key] = net.state_dict()
        predictions['SGRU-'+name] = np.sum(paths, axis=0)
        predictions['components-'+name] = np.stack(paths, axis=-1)
        if name == 'causal':
            predictions['SGRU-rolling'] = np.sum(rolling_paths, axis=0)
    net, lo, span, losses = fit_path(y[:1500], targets, seed=seed*10,
                                    epochs=config['epochs'], momentum=config['momentum'])
    h = np.stack([y[t-59:t+1] for t in origins])
    predictions['GRU'] = (recursive_forecast(net, (h-lo)*2/span-1)+1)*span/2+lo
    checkpoints['GRU'] = net.state_dict()
    log['GRU'] = dict(losses=losses, low=lo, span=span)
    predictions['Persistence'] = persistence(y, origins)
    ar = fit_ar(y[:1500])
    predictions['AR'] = predict_ar(ar, h)
    # Linear decomposed baselines help test whether the effect is GRU-specific.
    for name, comp in [('centered', a), ('causal', b)]:
        paths = []
        for j in range(3):
            valid = comp[:1500, j]
            valid = valid[np.isfinite(valid)]
            fit = fit_ar(valid, max_order=12)
            paths.append(predict_ar(fit, histories[name][:, :, j]))
        predictions['SAR-'+name] = np.sum(paths, axis=0)
    temporary = target.with_suffix('.partial.npz')
    np.savez_compressed(temporary, truth=truth, origins=origins,
                        origin_dates=dates[origins].strftime('%Y-%m').to_numpy(dtype=str),
                        **predictions)
    torch.save(checkpoints, output/'checkpoints'/f'seed_{seed:02d}.pt')
    (output/'training'/f'seed_{seed:02d}.json').write_text(json.dumps(log), encoding='utf-8')
    temporary.replace(target)  # completion marker after checkpoint and training log
    return dict(seed=seed, seconds=round(time.time()-start, 1), n_origins=len(origins), ar_order=ar['order'])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seasonal-period', type=int, choices=[6, 12], default=6)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--end', default='2020-12')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--skip-evaluation', action='store_true')
    args = parser.parse_args()
    config = dict(epochs=args.epochs, seasonal_period=args.seasonal_period,
                  momentum=args.momentum, end=args.end, lag=60, horizon=6,
                  split='1979-01', batch_size=32, hidden=10, lr=.001,
                  scaler='training-only minmax [-1,1]',
                  rolling='expanding preprocessing; frozen causal network weights',
                  data_sha256=sha256(ROOT/'data'/'pdo_monthly.csv'))
    code_files = sorted((ROOT/'src').glob('*.py')) + [Path(__file__)]
    config['training_code_sha256'] = hashlib.sha256(b''.join(
        p.name.encode()+p.read_bytes() for p in code_files
        if p.name not in ['evaluate.py', 'leakage_diagnostic.py'])).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for folder in ['predictions', 'training', 'checkpoints']:
        (args.output/folder).mkdir(exist_ok=True)
    manifest = args.output/'config.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous != config:
            raise RuntimeError('Configuration/code changed. Choose a new --output directory.')
    manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
    environment = dict(python=sys.version, platform=platform.platform(),
        torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
        scipy=scipy.__version__, statsmodels=statsmodels.__version__,
        threads_per_worker=1, workers=args.workers, device='cpu', seeds=list(range(args.seeds)))
    (args.output/'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    print('CONFIG', json.dumps(config), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_seed, seed, config, str(args.output)) for seed in range(args.seeds)]
        for job in as_completed(jobs):
            status = job.result()
            print(json.dumps(status), flush=True)
            with (args.output/'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(status)+'\n')
    if not args.skip_evaluation:
        from src.evaluate import evaluate_all
        evaluate_all(args.output)

if __name__ == '__main__':
    main()
