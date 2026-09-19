"""Recompute paired statistics from standardized saved predictions, without fitting."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.metrics import score
from src.bootstrap import seed_inference, block_inference
from src.utilities import initialize_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,help='run_all output root; omit to use the archived release predictions')
    parser.add_argument('--output',type=Path,default=ROOT/'reproduction_runs/recomputed_statistics')
    parser.add_argument('--repetitions',type=int,default=2000)
    parser.add_argument('--seed-repetitions',type=int,default=10000)
    parser.add_argument('--random-seed',type=int,default=20220964)
    parser.add_argument('--comparators',nargs='+',choices=['causal','expanding','ewma','plain_gru'],default=['causal','expanding','ewma'])
    args=parser.parse_args()
    if min(args.repetitions,args.seed_repetitions)<1:parser.error('Positive resample counts required.')
    def load(model):
        folder=args.run_root/model/'predictions' if args.run_root else ROOT/'predictions'/model
        files=sorted(folder.glob('seed_*.npz'))
        if not files:raise ValueError('No predictions in '+str(folder))
        values=[];truth=origins=None
        for f in files:
            with np.load(f) as z:
                if truth is None:truth,origins=z['y_true'],z['origins']
                else:
                    np.testing.assert_array_equal(truth,z['y_true'])
                    np.testing.assert_array_equal(origins,z['origins'])
                values.append(z['y_pred'])
        return np.stack(values),truth,origins,[f.stem for f in files]
    a,truth,origins,seeds=load('centered')
    config=dict(experiment='paired_inference',run_root=str(args.run_root.resolve()) if args.run_root else None,
                comparators=args.comparators, repetitions=args.repetitions, seed_repetitions=args.seed_repetitions,
                random_seed=args.random_seed,n_seeds=len(seeds),blocks=[12,24,60])
    out=initialize_run(args.output,config)
    rng=np.random.default_rng(args.random_seed);seed_rows=[];block_rows=[]
    for model in args.comparators:
        b,bt,bo,bs=load(model)
        np.testing.assert_array_equal(truth,bt);np.testing.assert_array_equal(origins,bo)
        if seeds!=bs:raise ValueError('Seed identities must be paired.')
        stats=seed_inference(score(truth,a),score(truth,b),rng,repetitions=args.seed_repetitions)
        stats['comparison']=model;seed_rows.append(stats)
        for block in [12,24,60]:
            stats=block_inference(truth,a,b,rng,block=block,repetitions=args.repetitions)
            stats['comparison']=model;block_rows.append(stats)
            print('Computed',model,'block',block,flush=True)
    pd.concat(seed_rows,ignore_index=True).to_csv(out/'seed_tests.csv',index=False)
    pd.concat(block_rows,ignore_index=True).to_csv(out/'block_bootstrap.csv',index=False)
    print('New Monte Carlo run; finite-resample intervals need not equal the archived run.')


if __name__=='__main__':main()
