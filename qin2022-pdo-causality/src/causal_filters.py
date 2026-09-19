"""Available-information filters; no test-set fitting or centered endpoints."""
import numpy as np
from .decomposition_causal import trailing_trend as _trailing
from .decomposition_rolling import vintage as _vintage, origin_inputs as _origin_inputs
from .decomposition_centered import components, seasonal_template


def trailing_trend(y, window=13):
    return _trailing(y, window)


def ewma_trend(y, alpha=1/7, warmup=12):
    y = np.asarray(y, dtype=float)
    if not len(y) or not 0 < alpha <= 1:
        raise ValueError('A nonempty series and 0 < alpha <= 1 are required.')
    trend = np.empty_like(y)
    trend[0] = y[0]
    for t in range(1, len(y)):
        trend[t] = alpha*y[t] + (1-alpha)*trend[t-1]
    trend[:warmup] = np.nan
    return trend


def ewma_components(y, split=1500, alpha=1/7):
    a, b = ewma_trend(y[:split], alpha), ewma_trend(y[split:], alpha)
    pattern = seasonal_template(y[:split], a, 12)
    return np.vstack([components(y[:split], a, pattern),
                      components(y[split:], b, pattern, split)])


def vintage(prefix, window=13, seasonal_period=12):
    return _vintage(prefix, window, seasonal_period)


def origin_inputs(y, origins, lag=60, window=13, seasonal_period=12):
    return _origin_inputs(y, origins, lag, window, seasonal_period)
