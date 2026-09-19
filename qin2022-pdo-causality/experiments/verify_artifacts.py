"""Fail if completed artifacts cannot support the claimed experiment counts."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.download_pdo import load_data,sha256
from src.decomposition_centered import decompose as centered
from src.model_sgru import GRUPath,recursive_forecast

def main():
    torch.set_num_threads(1)
    dates,y=load_data()
    assert len(y)==2004 and (dates.year<=1978).sum()==1500
    report={'checks':[],'n_networks':0,'n_families':0}
    for name,window in [('results',13),('results_window6',6),('results_season12',6)]:
        directory=ROOT/name
        files=sorted((directory/'predictions').glob('seed_*.npz'))
        assert len(files)==30,name
        assert [f.stem for f in files]==[f'seed_{s:02d}' for s in range(30)]
        config=json.loads((directory/'config.json').read_text())
        assert config['window']==window and config['epochs']==100
        assert config['data_sha256']==sha256(ROOT/'data/pdo_monthly.csv')
        metadata=json.loads((directory/'evaluation_manifest.json').read_text())
        assert metadata['n_seeds']==30
        summary=pd.read_csv(directory/'summary.csv')
        assert len(summary)==144
        assert np.isfinite(summary[['mean','std','ci_low','ci_high']]).all().all()
        for file in files:
            run=np.load(file);origins=run['origins']
            assert run['truth'].shape==(metadata['n_origins'],6)
            np.testing.assert_array_equal(run['truth'],np.stack([y[t+1:t+7] for t in origins]))
            for key in ['SGRU-centered','SGRU-causal','SGRU-rolling','GRU','AR','Persistence','SAR-centered','SAR-causal']:
                assert np.isfinite(run[key]).all()
            for method in ['centered','causal']:
                np.testing.assert_allclose(run['components-'+method].sum(-1),run['SGRU-'+method],rtol=1e-6,atol=1e-6)
            logs=json.loads((directory/'training'/f'{file.stem}.json').read_text())
            assert len(logs)==7
            assert all(len(log['losses'])==100 and np.isfinite(log['losses']).all() for log in logs.values())
        # Independently regenerate a saved pathway from an ordinary checkpoint.
        comp,_=centered(y,window=window,seasonal_period=config['seasonal_period'])
        for seed in [0,14,29]:
            run=np.load(directory/'predictions'/f'seed_{seed:02d}.npz')
            state=torch.load(directory/'checkpoints'/f'seed_{seed:02d}.pt',map_location='cpu',weights_only=True)
            scale=json.loads((directory/'training'/f'seed_{seed:02d}.json').read_text())['centered_T']
            net=GRUPath();net.load_state_dict(state['centered_T'])
            history=np.stack([comp[t-59:t+1,0] for t in run['origins']])
            pred=(recursive_forecast(net,(history-scale['low'])*2/scale['span']-1)+1)*scale['span']/2+scale['low']
            np.testing.assert_allclose(pred,run['components-centered'][:,:,0],rtol=0,atol=1e-7)
        report['checks'].append(dict(family=name,seeds=30,epochs=100,networks=210,
            n_origins=metadata['n_origins'],checkpoint_reconstruction_seeds=[0,14,29],status='PASS'))
        report['n_networks']+=210;report['n_families']+=1
    # Ensure the user's original inputs and scripts were not modified.
    for relative,expected in json.loads((ROOT/'audit/input_hashes.json').read_text()).items():
        assert hashlib.sha256((ROOT.parent/relative).read_bytes()).hexdigest()==expected,relative
    report['original_user_files_unchanged']=True
    report['operational_seeds']=len(list((ROOT/'results/operational').glob('seed_*.npz')))
    assert report['operational_seeds']==30
    report['fixed_model_intervention_seeds']=len(list((ROOT/'results/fixed_model_intervention').glob('seed_*.npz')))
    assert report['fixed_model_intervention_seeds']==30
    report['figures']=[p.name for p in sorted((ROOT/'figures').glob('*.png'))]
    assert len(report['figures'])>=6
    (ROOT/'audit/verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
