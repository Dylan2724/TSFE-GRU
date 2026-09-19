"""Recompute persistence, training-only BIC AR, and component-wise AR."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.decomposition import prepare_data
from src.baselines import persistence, fit_ar, predict_ar
from src.metrics import score, METRICS
from src.utilities import initialize_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reproduction_runs/baselines')
    args = parser.parse_args()
    d = prepare_data(); y, origins = d['y'], d['origins']
    history = np.stack([y[t-59:t+1] for t in origins])
    predictions = {'Persistence': persistence(y, origins),
                   'AR': predict_ar(fit_ar(y[:1500]), history)}
    for model in ['centered','causal']:
        c = d[model]
        histories = np.stack([c[t-59:t+1] for t in origins])
        paths = []
        for j in range(3):
            series = c[:1500,j]; series = series[np.isfinite(series)]
            paths.append(predict_ar(fit_ar(series, max_order=12), histories[:,:,j]))
        predictions['SAR-'+model] = np.sum(paths, axis=0)
    out = initialize_run(args.output, dict(experiment='baselines', n_origins=len(origins), max_ar_order=60))
    records = []
    with np.load(ROOT/'results/predictions/seed_00.npz') as archived:
        for model, pred in predictions.items():
            np.testing.assert_allclose(pred, archived[model], rtol=1e-6, atol=2e-6)
            values = score(d['truth'], pred)
            records.extend(dict(model=model, lead=l+1, metric=m, value=values[l,j])
                           for l in range(6) for j,m in enumerate(METRICS))
    np.savez_compressed(out/'predictions.npz', truth=d['truth'], origins=origins, **predictions)
    pd.DataFrame(records).to_csv(out/'metrics.csv', index=False)
    print('PASS: persistence, AR and component AR reproduce archived predictions.')
    print('Additional ARIMA(6,0,5) implementation: experiments/arima_paper_baseline.py; archived scores included in results/baselines.csv.')


if __name__ == '__main__':
    main()
