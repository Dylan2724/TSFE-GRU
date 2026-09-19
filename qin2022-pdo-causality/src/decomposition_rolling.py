"""Origin-by-origin expanding preprocessing, frozen pre-1979 GRU weights."""
import numpy as np
from .decomposition_causal import trailing_trend
from .decomposition_centered import seasonal_template, components

def vintage(prefix, window=6, seasonal_period=6):
    """API takes a prefix only: no post-origin values are accessible."""
    prefix = np.asarray(prefix)
    trend = trailing_trend(prefix, window)
    pattern = seasonal_template(prefix, trend, seasonal_period)
    c = components(prefix, trend, pattern)
    valid = c[np.isfinite(c).all(axis=1)]
    lo, hi = valid.min(axis=0), valid.max(axis=0)
    span = np.maximum(hi-lo, 1e-12)
    return c, lo, span, pattern

def origin_inputs(y, origins, lag=60, window=6, seasonal_period=6):
    history, lows, spans, patterns = [], [], [], []
    for origin in origins:
        c, lo, span, pattern = vintage(y[:origin+1], window, seasonal_period)
        history.append(c[-lag:])
        lows.append(lo)
        spans.append(span)
        patterns.append(pattern)
    return np.array(history), np.array(lows), np.array(spans), np.array(patterns)
