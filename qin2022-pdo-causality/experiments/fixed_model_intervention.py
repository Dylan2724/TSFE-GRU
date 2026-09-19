"""Remove future input information with the SAME trained centered networks.

At each origin retain the centered trend where computable, then carry the last
available trend forward for the final half-window points, as suggested in SI. Recompute
R=y-T-S. All 60 raw input values, seasonal template, scalers and weights are fixed.
This is an endpoint-policy sensitivity, not a uniquely optimal causal endpoint.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import sys
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.download_pdo import load_data
from src.decomposition_centered import centered_trend,seasonal_template,components
from src.model_sgru import GRUPath,recursive_forecast
from src.evaluate import score,seed_inference,block_inference,METRICS

def history_at_origin(test_prefix,pattern,split=1500,window=13):
    trend=centered_trend(test_prefix,window=window)
    last=np.flatnonzero(np.isfinite(trend))[-1]
    trend[last+1:]=trend[last]
    return components(test_prefix,trend,pattern,split)[-60:]

def main():
    torch.set_num_threads(1)
    directory=ROOT/'results'
    config=json.loads((directory/'config.json').read_text())
    dates,y=load_data(config['end'])
    window=config.get('window',6)
    radius=window//2
    pattern=seasonal_template(y[:1500],centered_trend(y[:1500],window=window),config['seasonal_period'])
    files=sorted((directory/'predictions').glob('seed_*.npz'))
    original=np.load(files[0]);origins=original['origins'];truth=original['truth']
    histories=np.stack([history_at_origin(y[1500:t+1],pattern,window=window) for t in origins])
    assert np.isfinite(histories).all()
    # Future perturbation cannot affect the prefixes passed to the preprocessor.
    t=int(origins[len(origins)//2]);changed=y.copy();changed[t+1:]+=100
    np.testing.assert_array_equal(history_at_origin(y[1500:t+1],pattern,window=window),
                                  history_at_origin(changed[1500:t+1],pattern,window=window))
    output=directory/'fixed_model_intervention';output.mkdir(exist_ok=True)
    original_predictions=[];safe_predictions=[];rows=[]
    for file in files:
        seed=int(file.stem.split('_')[-1])
        state=torch.load(directory/'checkpoints'/f'seed_{seed:02d}.pt',map_location='cpu',weights_only=True)
        logs=json.loads((directory/'training'/f'seed_{seed:02d}.json').read_text())
        paths=[]
        for j,c in enumerate(['T','S','R']):
            key='centered_'+c
            net=GRUPath();net.load_state_dict(state[key]);scale=logs[key]
            p=recursive_forecast(net,(histories[:,:,j]-scale['low'])*2/scale['span']-1)
            paths.append((p+1)*scale['span']/2+scale['low'])
        prediction=np.sum(paths,axis=0)
        reference=np.load(file)['SGRU-centered']
        original_predictions.append(reference);safe_predictions.append(prediction)
        np.savez_compressed(output/file.name,prediction=prediction,truth=truth,origins=origins)
        s=score(truth,prediction)
        for l in range(6):
            rows.append(dict(seed=seed,lead=l+1,n_origins=len(origins),**dict(zip(METRICS,s[l]))))
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    a=np.stack(original_predictions);b=np.stack(safe_predictions)
    rng=np.random.default_rng(972112)
    seed_stats=seed_inference(score(truth,a),score(truth,b),rng)
    time_stats=block_inference(truth,a,b,rng)
    seed_stats.merge(time_stats.drop(columns='delta_mean'),on=['lead','metric']).to_csv(output/'significance.csv',index=False)
    (output/'README.md').write_text(
        '# Fixed-centered-model origin-safe intervention\n\n'
        'Same centered-trained networks, training scalers, seasonal template, raw history and forecast origins. '
        f'Only the final {radius} trend inputs (and their compensating residuals) are revised at each origin: '
        f'the last available centered trend, T[t-{radius}], is carried forward through t. '
        'This makes the input construction future-invariant and implements one endpoint strategy mentioned in the SI. '
        'The comparison avoids retraining and wholesale replacement of the historical filter, but a changed endpoint representation '
        'can introduce train/inference distribution shift. It is not a unique decomposition of the causal effect. '
        'Positive differences mean the future-informed original inputs performed better.\n',encoding='utf-8')
    print('Fixed-model intervention complete',len(files),'seeds',flush=True)

if __name__=='__main__':
    main()
