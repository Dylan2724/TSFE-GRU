"""Impulse-response and future-perturbation evidence, independent of forecasting."""
import argparse
import inspect
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.seasonal import seasonal_decompose
from src.decomposition_centered import centered_trend, decompose as centered
from src.decomposition_causal import trailing_trend, decompose as causal
from src.decomposition_rolling import vintage
from src.download_pdo import load_data

def recover_future_from_centered_history(trend_history, raw_history, window=13):
    """A leakage oracle, NOT a valid forecast: both arguments end at origin t.

    Centered features encode future raw observations, which finite differencing
    can recover exactly. This function receives no future observations.
    """
    trend_history=np.asarray(trend_history)
    raw_history=np.asarray(raw_history)
    assert len(trend_history)==len(raw_history)
    t=len(raw_history)-1;radius=window//2;recovered=[]
    for lead in range(1,radius+1):
        s=t+lead-radius
        delta=trend_history[s]-trend_history[s-1]
        if window%2:
            value=window*delta+raw_history[t+lead-window]
        else:
            previous=raw_history[t] if lead==1 else recovered[-1]
            value=2*window*delta+raw_history[s-radius]+raw_history[s-radius-1]-previous
        recovered.append(value)
    return np.asarray(recovered)

def impulse_weights(kind, t=30, n=80, window=6):
    function = centered_trend if kind == 'centered' else trailing_trend
    weights = []
    for j in range(n):
        pulse = np.zeros(n)
        pulse[j] = 1
        weight = function(pulse, window=window)[t]
        if abs(weight) > 1e-12:
            weights.append(dict(offset=j-t, weight=float(weight)))
    return weights

def audit(date='2000-01', window=13):
    dates, y = load_data()
    t = dates.get_loc(pd.Timestamp(date+'-01'))
    if t < 1500+window or t > len(y)-window:
        raise ValueError('Choose an interior test-period month with all trend weights available.')
    outputs = dict(statsmodels_version=statsmodels.__version__,
                   signature=str(inspect.signature(seasonal_decompose)), date=date, window=window)
    for name in ['centered', 'causal']:
        weights = impulse_weights(name, window=window)
        outputs[name] = dict(observations=[dict(**w, date=str(dates[t+w['offset']].date()),
            value=float(y[t+w['offset']])) for w in weights],
            future_information_used=any(w['offset'] > 0 for w in weights))
        print('\n'+name+': Which raw observations are used to construct T_t?')
        for w in outputs[name]['observations']:
            print('t{:+d} {} weight={:.12g} value={:.4f}'.format(w['offset'],w['date'],w['weight'],w['value']))
        print('future information used:', outputs[name]['future_information_used'])
    perturbed = y.copy()
    perturbed[t+1:] += np.random.default_rng(137).normal(0, 10, len(y)-t-1)
    ca, _ = centered(y, window=window, seasonal_period=12)
    ca2, _ = centered(perturbed, window=window, seasonal_period=12)
    cb, _ = causal(y, window=window, seasonal_period=12)
    cb2, _ = causal(perturbed, window=window, seasonal_period=12)
    rt1 = vintage(y[:t+1], window=window, seasonal_period=12)
    rt2 = vintage(perturbed[:t+1], window=window, seasonal_period=12)
    outputs['perturbation'] = dict(
        centered_T_at_t_change=float(ca2[t, 0]-ca[t, 0]),
        causal_max_component_change_through_t=float(np.nanmax(np.abs(cb2[:t+1]-cb[:t+1]))),
        rolling_max_component_change=float(np.nanmax(np.abs(rt2[0]-rt1[0]))),
        rolling_scaler_change=float(np.max(np.abs(rt2[1]-rt1[1]))))
    recovered=recover_future_from_centered_history(ca[t-59:t+1,0],y[t-59:t+1],window)
    outputs['leakage_oracle']=dict(description='Exact reconstruction from centered feature history ending at t; NOT an operational forecast',
        leads=list(range(1,len(recovered)+1)),recovered=recovered.tolist(),
        actual=y[t+1:t+1+len(recovered)].tolist(),
        max_absolute_error=float(np.max(np.abs(recovered-y[t+1:t+1+len(recovered)]))))
    # Negative control: two_sided=False has SEVEN weighted lags with period=6.
    weights = []
    for j in range(80):
        pulse = np.zeros(80); pulse[j] = 1
        w = seasonal_decompose(pulse, period=6, two_sided=False).trend[30]
        if w > 1e-12:
            weights.append(dict(offset=j-30, weight=float(w)))
    outputs['statsmodels_two_sided_false_weights'] = weights
    (ROOT/'audit'/f'leakage_diagnostic_window{window}.json').write_text(json.dumps(outputs, indent=2), encoding='utf-8')
    if window == 13:
        (ROOT/'audit'/'leakage_diagnostic.json').write_text(json.dumps(outputs, indent=2), encoding='utf-8')
    (ROOT/'audit'/'statsmodels_seasonal_decompose_source.py.txt').write_text(
        inspect.getsource(seasonal_decompose), encoding='utf-8')
    print('\nDefaults:', outputs['signature'])
    print('Future-perturbation check:', outputs['perturbation'])
    print('Leakage oracle:',outputs['leakage_oracle'])
    return outputs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', default='2000-01')
    parser.add_argument('--window', type=int, default=13)
    args=parser.parse_args()
    audit(args.date,args.window)
