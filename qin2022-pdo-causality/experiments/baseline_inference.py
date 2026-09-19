"""Paired comparisons supporting (or refuting) the decomposition advantage."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.evaluate import score,seed_inference,block_inference

def main():
    directory=ROOT/'results'
    runs=[dict(np.load(f)) for f in sorted((directory/'predictions').glob('seed_*.npz'))]
    truth=runs[0]['truth'];rng=np.random.default_rng(48315);rows=[]
    for first,second in [('SGRU-centered','GRU'),('SGRU-causal','GRU'),('SAR-centered','SAR-causal')]:
        stochastic=first.startswith('SGRU')
        selected=runs if stochastic else runs[:1]
        a=np.stack([r[first] for r in selected]);b=np.stack([r[second] for r in selected])
        time=block_inference(truth,a,b,rng)
        if stochastic:
            seed=seed_inference(score(truth,a),score(truth,b),rng)
            result=seed.merge(time.drop(columns='delta_mean'),on=['lead','metric'])
        else:
            result=time
        result['first_model']=first;result['second_model']=second
        result['positive_means']='first model has higher skill'
        rows.append(result)
        print('Completed baseline inference',first,second,flush=True)
    pd.concat(rows,ignore_index=True).to_csv(directory/'baseline_significance.csv',index=False)

if __name__=='__main__':
    main()
