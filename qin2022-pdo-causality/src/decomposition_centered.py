"""Split first. Explicitly retain statsmodels' default centered filter."""
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose

def seasonal_template(y, trend, period=6, offset=0):
    phase = (np.arange(len(y)) + offset) % period
    detrended = np.asarray(y) - trend
    pattern = np.array([np.nanmean(detrended[phase == i]) for i in range(period)])
    return pattern - pattern.mean()

def components(y, trend, pattern, offset=0):
    season = pattern[(np.arange(len(y)) + offset) % len(pattern)]
    return np.column_stack((trend, season, np.asarray(y)-trend-season))

def centered_trend(y, window=6):
    # For an even period, this is a window+1-point filter with half endpoints.
    return seasonal_decompose(np.asarray(y), model='additive', period=window,
                              two_sided=True, extrapolate_trend=0).trend

def decompose(y, split=1500, window=6, seasonal_period=6):
    y = np.asarray(y)
    train_trend = centered_trend(y[:split], window)
    test_trend = centered_trend(y[split:], window)
    pattern = seasonal_template(y[:split], train_trend, seasonal_period)
    return np.vstack((components(y[:split], train_trend, pattern),
                      components(y[split:], test_trend, pattern, split))), pattern
