"""Compare retained individual-CPU checkpoints with completed CUDA seed matches."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.evaluate import score

def main():
    rows=[];first_epoch=[]
    for family,directory in [('literal_si','results'),('window6','results_window6'),('season12','results_season12')]:
        reference=ROOT/'audit/cpu_reference'/family
        for file in sorted((reference/'predictions').glob('seed_*.npz')):
            seed=int(file.stem.split('_')[-1]);cpu=np.load(file);cuda=np.load(ROOT/directory/'predictions'/file.name)
            np.testing.assert_array_equal(cpu['origins'],cuda['origins'])
            np.testing.assert_array_equal(cpu['truth'],cuda['truth'])
            for model in ['SGRU-centered','SGRU-causal','SGRU-rolling','GRU']:
                a=score(cpu['truth'],cpu[model]);b=score(cuda['truth'],cuda[model])
                for lead in range(6):
                    rows.append(dict(family=family,seed=seed,model=model,lead=lead+1,
                        R_cpu=a[lead,0],R_cuda=b[lead,0],delta_R_cuda_minus_cpu=b[lead,0]-a[lead,0]))
            a=json.loads((reference/'training'/f'seed_{seed:02d}.json').read_text())
            b=json.loads((ROOT/directory/'training'/f'seed_{seed:02d}.json').read_text())
            for key in a:
                first_epoch.append(dict(family=family,seed=seed,pathway=key,
                    first_epoch_loss_difference=b[key]['losses'][0]-a[key]['losses'][0]))
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'audit/backend_comparison.csv',index=False)
    pd.DataFrame(first_epoch).to_csv(ROOT/'audit/backend_first_epoch_loss.csv',index=False)
    print(frame.groupby(['family','model']).delta_R_cuda_minus_cpu.agg(['mean','min','max']).to_string())

if __name__=='__main__':
    main()
