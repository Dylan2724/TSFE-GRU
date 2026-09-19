"""Prespecified EWMA sensitivity, paired with the existing literal-SI experiment."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decomposition_centered import seasonal_template, components
from src.model_sgru import GRUPath, recursive_forecast
from src.evaluate import score, seed_inference, block_inference

OUT = ROOT / 'results_ewma'
ALPHA = 1 / 7

def trend(y):
    result = np.empty(len(y), dtype=float)
    result[0] = y[0]
    for t in range(1, len(y)):
        result[t] = ALPHA*y[t] + (1-ALPHA)*result[t-1]
    result[:12] = np.nan  # identical warm-up support to primary trailing MA
    return result

def data():
    y = pd.read_csv(ROOT/'data/pdo_monthly.csv').pdo.to_numpy()
    tr, te = trend(y[:1500]), trend(y[1500:])
    pattern = seasonal_template(y[:1500], tr, 12)
    c = np.vstack([components(y[:1500], tr, pattern), components(y[1500:], te, pattern, 1500)])
    for t in [1600, 1750, 1900]:
        altered = y.copy(); altered[t+1:] += 1000
        changed = components(altered[1500:], trend(altered[1500:]), pattern, 1500)
        np.testing.assert_allclose(c[1500:t+1], changed[:t-1499], equal_nan=True, atol=0, rtol=0)
    return y, c

def prepare():
    package = OUT/'compute'; package.mkdir(parents=True, exist_ok=True)
    if (package/'trained.npz').exists():
        raise RuntimeError('Completed EWMA training exists; do not overwrite.')
    source = ROOT/'results/compute'
    meta = json.loads((source/'package.json').read_text())
    chosen = [i for i,g in enumerate(meta['groups']) if g['key'].startswith('causal_')]
    _, c = data()
    series, groups = [], []
    for i in chosen:
        g = dict(meta['groups'][i]); j = ['T','S','R'].index(g['key'].split('_')[1])
        raw = c[:1500,j]; lo, hi = np.nanmin(raw), np.nanmax(raw); span = max(hi-lo, 1e-12)
        series.append(((raw-lo)*2/span-1).astype(np.float32))
        g.update(low=float(lo), span=float(span)); groups.append(g)
    initial = np.load(source/'initial.npz')
    np.savez_compressed(package/'initial.npz', **{k:initial[k][chosen] for k in initial.files})
    targets = np.load(source/'training_data.npz')['targets']
    np.savez_compressed(package/'training_data.npz', series=np.stack(series,axis=1), targets=targets)
    orders = np.load(source/'permutations.npy', mmap_mode='r')
    np.save(package/'permutations.npy', orders[:,:,chosen])
    config = dict(alpha=ALPHA, seeds=30, epochs=100, lag=60, horizon=6, seasonal_period=12,
                  alpha_rule='2/(13+1): mean age 6; white-noise variance gain 1/13',
                  initialization='first observation of each split; first 12 values discarded',
                  scaling='training only', paired_source='results', future_perturbation_test='PASS')
    (package/'package.json').write_text(json.dumps(dict(config=config,groups=groups),indent=2))
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    print('Prepared 90 independent EWMA pathways, paired initialization and batch order.', flush=True)

def finish():
    torch.set_num_threads(1)
    meta = json.loads((OUT/'compute/package.json').read_text())
    weights = np.load(OUT/'compute/trained.npz')
    losses = np.load(OUT/'compute/losses.npy')
    assert losses.shape == (100,90) and np.isfinite(losses).all()
    y,c = data(); base = np.load(ROOT/'results/predictions/seed_00.npz')
    origins, truth = base['origins'], base['truth']
    histories = np.stack([c[t-59:t+1] for t in origins])
    target_check = np.stack([y[t+1:t+7] for t in origins])
    np.testing.assert_array_equal(truth,target_check)
    predictions, centered = [], []
    for name in ['predictions','checkpoints','training']:
        (OUT/name).mkdir(exist_ok=True)
    for seed in range(30):
        paths, checkpoint, training = [], {}, {}
        for i,g in enumerate(meta['groups']):
            if g['seed'] != seed: continue
            j = ['T','S','R'].index(g['key'].split('_')[1]); lo,span = g['low'],g['span']
            state={k:torch.tensor(weights[k][i]) for k in weights.files}
            net=GRUPath();net.load_state_dict(state)
            p=recursive_forecast(net,(histories[:,:,j]-lo)*2/span-1)
            paths.append((p+1)*span/2+lo);checkpoint[g['key']]=state
            training[g['key']]={'low':lo,'span':span,'losses':losses[:,i].tolist()}
        pred=np.sum(paths,axis=0);predictions.append(pred)
        original=np.load(ROOT/f'results/predictions/seed_{seed:02d}.npz')
        np.testing.assert_array_equal(origins,original['origins'])
        centered.append(original['SGRU-centered'])
        np.savez_compressed(OUT/f'predictions/seed_{seed:02d}.npz',truth=truth,origins=origins,
                            origin_dates=base['origin_dates'],**{'SGRU-EWMA':pred})
        torch.save(checkpoint,OUT/f'checkpoints/seed_{seed:02d}.pt')
        (OUT/f'training/seed_{seed:02d}.json').write_text(json.dumps(training))
    predictions=np.stack(predictions);centered=np.stack(centered)
    values=score(truth,predictions); a=score(truth,centered)
    records=[dict(seed=s,lead=l+1,n_origins=len(origins),**dict(zip(['R','RMSE','MAE'],values[s,l])))
             for s in range(30) for l in range(6)]
    pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
    rng=np.random.default_rng(130007)
    boot=values[rng.integers(0,30,(10000,30))].mean(axis=1)
    records=[dict(lead=l+1,metric=m,mean=values[:,l,j].mean(),std=values[:,l,j].std(ddof=1),
                  ci_low=np.quantile(boot[:,l,j],.025),ci_high=np.quantile(boot[:,l,j],.975),n_seeds=30)
             for l in range(6) for j,m in enumerate(['R','RMSE','MAE'])]
    pd.DataFrame(records).to_csv(OUT/'summary.csv',index=False)
    seedstats=seed_inference(a,values,rng)
    blocks=[]
    for block in [12,24,60]:
        print('EWMA paired block bootstrap',block,flush=True)
        b=block_inference(truth,centered,predictions,rng,block=block,repetitions=2000)
        blocks.append(b)
        if block==24:
            combined=seedstats.merge(b.drop(columns='delta_mean'),on=['lead','metric'])
            combined.to_csv(OUT/'significance.csv',index=False)
    pd.concat(blocks).to_csv(OUT/'block_length_sensitivity.csv',index=False)
    print(pd.DataFrame(records).query("metric == 'R'").to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','finish'])
    args=parser.parse_args();prepare() if args.action=='prepare' else finish()
