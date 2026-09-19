"""Literal SI sensitivity: k=6 -> m=13, calendar-month seasonal template.

Separate 30-seed family with 13-point centered versus 13-point trailing filters.
The primary requested six-point experiment is unchanged.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import run_30_seeds as base
import numpy as np
import torch

def prepare(config):
    dates,y=base.load_data(config['end'])
    split,lag,horizon=1500,60,6
    a,_=base.centered(y,window=13,seasonal_period=12)
    b,_=base.causal(y,window=13,seasonal_period=12)
    targets=np.array([t for t in range(lag,split)
        if np.isfinite(a[t-lag:t+1]).all() and np.isfinite(b[t-lag:t+1]).all()])
    origins=np.array([t for t in range(split+lag-1,len(y)-horizon)
        if np.isfinite(a[t-lag+1:t+1]).all() and np.isfinite(b[t-lag+1:t+1]).all()
        and np.isfinite(a[t+1:t+horizon+1]).all()])
    histories={name:np.stack([c[t-lag+1:t+1] for t in origins])
               for name,c in [('centered',a),('causal',b)]}
    rolling,lo,span,pattern=base.origin_inputs(y,origins,window=13,seasonal_period=12)
    truth=np.stack([y[t+1:t+horizon+1] for t in origins])
    return dates,y,a,b,targets,origins,histories,rolling,lo,span,truth,pattern

def worker(seed,config,output):
    base.prepare=prepare
    return base.run_seed(seed,config,output)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,default=30)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--output',type=Path,default=base.ROOT/'results_literal_si')
    args=parser.parse_args()
    config=dict(end='2020-12',epochs=args.epochs,seasonal_period=12,window=13,
        momentum=.9,lag=60,horizon=6,split='1979-01',batch_size=32,hidden=10,lr=.001,
        interpretation='Literal SI: k=6, m=2k+1=13; calendar-month seasonality',
        scaler='training-only minmax [-1,1]',rolling='expanding preprocessing; frozen causal network weights',
        data_sha256=base.sha256(base.ROOT/'data'/'pdo_monthly.csv'))
    code=sorted((base.ROOT/'src').glob('*.py'))+[Path(__file__),Path(base.__file__)]
    config['training_code_sha256']=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes()
        for p in code if p.name not in ['evaluate.py','leakage_diagnostic.py'])).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    for folder in ['predictions','training','checkpoints']:
        (args.output/folder).mkdir(exist_ok=True)
    path=args.output/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise RuntimeError('Configuration/code mismatch; use another output directory.')
    path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    env=dict(python=sys.version,torch=torch.__version__,workers=args.workers,device='cpu',seeds=list(range(args.seeds)))
    (args.output/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print('LITERAL SI',json.dumps(config),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(worker,s,config,str(args.output)) for s in range(args.seeds)]
        for job in as_completed(jobs):
            result=job.result();print(json.dumps(result),flush=True)
            with (args.output/'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(result)+'\n')

if __name__=='__main__':
    main()
