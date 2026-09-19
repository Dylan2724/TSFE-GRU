"""Put filter interpretations on identical forecast origins before comparison."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.evaluate import score,METRICS,REPORTED

def main():
    families={'SI m=13, S=12':ROOT/'results',
              'm=6, S=6':ROOT/'results_window6',
              'm=6, S=12':ROOT/'results_season12'}
    families={k:v for k,v in families.items() if len(list((v/'predictions').glob('seed_*.npz')))==30}
    if 'SI m=13, S=12' not in families:
        raise RuntimeError('Primary 30-seed result is required first')
    origins=[np.load(v/'predictions'/'seed_00.npz')['origins'] for v in families.values()]
    common=origins[0]
    for values in origins[1:]:
        common=np.intersect1d(common,values)
    rows=[]
    for family,directory in families.items():
        for seed in range(30):
            run=np.load(directory/'predictions'/f'seed_{seed:02d}.npz')
            index=np.searchsorted(run['origins'],common)
            np.testing.assert_array_equal(run['origins'][index],common)
            for model in ['SGRU-centered','SGRU-causal','SGRU-rolling','GRU','SAR-centered','SAR-causal']:
                values=score(run['truth'][index],run[model][index])
                for lead in range(6):
                    for j,metric in enumerate(METRICS):
                        rows.append(dict(family=family,model=model,seed=seed,lead=lead+1,metric=metric,
                            value=values[lead,j],n_origins=len(common)))
    df=pd.DataFrame(rows)
    output=ROOT/'results'/'interpretations';output.mkdir(exist_ok=True)
    df.to_csv(output/'metrics_common_origins.csv',index=False)
    summary=df.groupby(['family','model','lead','metric']).value.agg(['mean','std','count']).reset_index()
    summary.to_csv(output/'summary_common_origins.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,model,title in zip(axes,['SGRU-centered','SGRU-causal'],['Centered interpretation','Causal counterpart']):
        ax.plot(range(1,7),REPORTED['R'],'ks--',label='Qin reported SGRU')
        for family in families:
            s=summary[(summary.family==family)&(summary.model==model)&(summary.metric=='R')].sort_values('lead')
            ax.errorbar(s.lead,s['mean'],yerr=s['std'],fmt='o-',capsize=3,label=family)
        ax.set_title(title);ax.set_xlabel('Lead (months)');ax.set_ylabel('Pearson R')
        ax.set_xticks(range(1,7));ax.set_ylim(0,1);ax.grid(alpha=.15);ax.legend(fontsize=9)
    fig.suptitle(f'Filter interpretations on {len(common)} identical forecast origins')
    fig.text(.5,.01,'Error bars: across-seed SD; matching the reported curve does not authenticate the original code.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures'/'fig6_filter_interpretations.png',dpi=220);plt.close(fig)
    metadata=dict(families=list(families),n_common_origins=len(common),
        warning='Common-date scores isolate evaluation-date changes; training samples still follow each filter support.')
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(summary[(summary.model=='SGRU-centered')&(summary.metric=='R')].to_string(index=False))

if __name__=='__main__':
    main()
