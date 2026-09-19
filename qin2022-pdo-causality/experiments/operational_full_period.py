"""Forecast from Dec 1978 using observed pre-1979 history; no retraining.

Supplementary causal evaluation spanning all 1979-2020 target months (lead-specific
validity masks). The matched A/B comparison remains in results/summary.csv.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.download_pdo import load_data
from src.decomposition_causal import trailing_trend
from src.decomposition_centered import seasonal_template,components
from src.decomposition_rolling import origin_inputs
from src.model_sgru import GRUPath,recursive_forecast
from src.baselines import fit_ar,predict_ar,persistence
from src.evaluate import score,METRICS

def main():
    torch.set_num_threads(1)
    directory=ROOT/'results'
    config=json.loads((directory/'config.json').read_text())
    dates,y=load_data(config['end'])
    origins=np.arange(1499,len(y)-1)
    horizon=6
    truth=np.full((len(origins),horizon),np.nan)
    for lead in range(1,7):
        valid=origins+lead<len(y)
        truth[valid,lead-1]=y[origins[valid]+lead]
    window=config.get('window',6)
    trend=trailing_trend(y,window=window)
    pattern=seasonal_template(y[:1500],trend[:1500],config['seasonal_period'])
    c=components(y,trend,pattern)
    histories=np.stack([c[t-59:t+1] for t in origins])
    rolling,lo,span,_=origin_inputs(y,origins,window=window,seasonal_period=config['seasonal_period'])
    raw=np.stack([y[t-59:t+1] for t in origins])
    baselines={'Persistence':persistence(y,origins),'AR':predict_ar(fit_ar(y[:1500]),raw)}
    rows=[]
    output=directory/'operational';output.mkdir(exist_ok=True)
    for checkpoint in sorted((directory/'checkpoints').glob('seed_*.pt')):
        seed=int(checkpoint.stem.split('_')[-1])
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        logs=json.loads((directory/'training'/f'seed_{seed:02d}.json').read_text())
        predictions=dict(baselines)
        static_paths=[];rolling_paths=[]
        for j,component in enumerate(['T','S','R']):
            key='causal_'+component
            net=GRUPath();net.load_state_dict(state[key]); scale=logs[key]
            x=(histories[:,:,j]-scale['low'])*2/scale['span']-1
            p=recursive_forecast(net,x)
            static_paths.append((p+1)*scale['span']/2+scale['low'])
            x=(rolling[:,:,j]-lo[:,j,None])*2/span[:,j,None]-1
            p=recursive_forecast(net,x)
            rolling_paths.append((p+1)*span[:,j,None]/2+lo[:,j,None])
        predictions['SGRU-causal']=np.sum(static_paths,axis=0)
        predictions['SGRU-rolling']=np.sum(rolling_paths,axis=0)
        net=GRUPath();net.load_state_dict(state['GRU']);scale=logs['GRU']
        predictions['GRU']=(recursive_forecast(net,(raw-scale['low'])*2/scale['span']-1)+1)*scale['span']/2+scale['low']
        np.savez_compressed(output/f'seed_{seed:02d}.npz',origins=origins,truth=truth,**predictions)
        for name,pred in predictions.items():
            if name in baselines and seed!=0:
                continue
            for l in range(6):
                valid=np.isfinite(truth[:,l])
                metrics=score(truth[valid,l,None],pred[valid,l,None])[0]
                rows.append(dict(model=name,seed=seed if name not in baselines else -1,
                    lead=l+1,n_origins=int(valid.sum()),first_target=str(dates[origins[valid][0]+l+1].date()),
                    last_target=str(dates[origins[valid][-1]+l+1].date()),**dict(zip(METRICS,metrics))))
        print('Operational predictions seed',seed,flush=True)
    df=pd.DataFrame(rows);df.to_csv(output/'metrics.csv',index=False)
    long=df.melt(id_vars=['model','seed','lead','n_origins','first_target','last_target'],value_vars=METRICS,var_name='metric')
    summary=long.groupby(['model','lead','metric']).value.agg(['mean','std','count']).reset_index()
    summary.to_csv(output/'summary.csv',index=False)
    (output/'README.md').write_text(
        '# Causal forecasts initialized from pre-1979 history\n\n'
        'The first origin is December 1978. Predictions always recurse six steps, including when not all six targets are observed. '
        'Metrics use a lead-specific finite-target mask: 504 lead-1 pairs, decreasing to 499 lead-6 pairs; each lead ends December 2020. '
        'The networks and static normalizers were fit before 1979. Causal seasonal templates use pre-1979 data; '
        'rolling templates and normalizers use only each origin prefix. No test-period gradient updates occur. '
        'These scores use different dates from the primary split-local comparison and must not be directly subtracted from centered scores.\n',encoding='utf-8')

if __name__=='__main__':
    main()
