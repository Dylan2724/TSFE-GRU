"""Six equal trailing weights; two_sided=False alone is NOT this filter."""
import numpy as np
import pandas as pd
from .decomposition_centered import seasonal_template, components

def trailing_trend(y, window=6):
    return pd.Series(np.asarray(y)).rolling(window, min_periods=window).mean().to_numpy()

def decompose(y, split=1500, window=6, seasonal_period=6):
    y = np.asarray(y)
    # Reset at the split for a matched split-local A/B comparison.
    train_trend = trailing_trend(y[:split], window)
    test_trend = trailing_trend(y[split:], window)
    pattern = seasonal_template(y[:split], train_trend, seasonal_period)
    return np.vstack((components(y[:split], train_trend, pattern),
                      components(y[split:], test_trend, pattern, split))), pattern
