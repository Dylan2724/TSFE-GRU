"""SI Table S1 ARIMA(6,0,5), one training fit and sequential state updates."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import json
import sys
import warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from src.download_pdo import load_data
from src.evaluate import score,METRICS

def main():
    dates,y=load_data()
    directory=ROOT/'results'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit=ARIMA(y[:1500],order=(6,0,5),trend='c').fit(method_kwargs={'maxiter':1000})
    converged=bool(fit.mle_retvals.get('converged',False))
    if not converged:
        raise RuntimeError('ARIMA fit did not converge; do not publish this baseline.')
    parameters=dict(zip(fit.param_names,fit.params.tolist()))
    # Parameters are frozen. Filtering the prefix yields the state available at each origin.
    # Forecasts are produced BEFORE updating with the next observed monthly value.
    origins=np.arange(1499,len(y)-6)
    predictions=[]
    for origin in origins:
        predictions.append(np.asarray(fit.forecast(6)))
        if origin+1 < len(y):
            fit=fit.extend(y[origin+1:origin+2])
    prediction=np.stack(predictions)
    truth=np.stack([y[t+1:t+7] for t in origins])
    matched=np.load(directory/'predictions'/'seed_00.npz')['origins']
    mask=np.isin(origins,matched)
    s=score(truth[mask],prediction[mask])
    rows=[dict(model='ARIMA(6,0,5)',lead=l+1,n_origins=int(mask.sum()),**dict(zip(METRICS,s[l]))) for l in range(6)]
    output=directory/'arima_paper_baseline';output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    np.savez_compressed(output/'predictions.npz',origins=origins,truth=truth,prediction=prediction)
    metadata=dict(order=[6,0,5],trend='constant',fit_period='1854-1978',
        converged=converged,parameters=parameters,
        state_updates='observations through origin only; no parameter refits',
        warnings=[str(w.message) for w in caught])
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    main()
