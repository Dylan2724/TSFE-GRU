"""Exact algebraic extraction of future targets encoded in centered features."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.download_pdo import load_data
from src.decomposition_centered import decompose
from src.leakage_diagnostic import recover_future_from_centered_history
from src.evaluate import score,METRICS

def main():
    dates,y=load_data();rows=[];details=[]
    for window in [6,13]:
        c,_=decompose(y,window=window,seasonal_period=12)
        radius=window//2
        origins=np.arange(1571,len(y)-radius)
        predictions=np.stack([recover_future_from_centered_history(c[t-59:t+1,0],y[t-59:t+1],window) for t in origins])
        truth=np.stack([y[t+1:t+1+radius] for t in origins])
        values=score(truth,predictions)
        for l in range(radius):
            rows.append(dict(window=window,lead=l+1,n_origins=len(origins),
                max_absolute_error=float(np.max(abs(predictions[:,l]-truth[:,l]))),**dict(zip(METRICS,values[l]))))
        for i,t in enumerate(origins):
            for l in range(radius):
                details.append(dict(window=window,origin=str(dates[t].date()),lead=l+1,
                    observed=truth[i,l],recovered_from_feature_history=predictions[i,l]))
    pd.DataFrame(rows).to_csv(ROOT/'audit'/'leakage_oracle_metrics.csv',index=False)
    pd.DataFrame(details).to_csv(ROOT/'audit'/'leakage_oracle_predictions.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    main()
