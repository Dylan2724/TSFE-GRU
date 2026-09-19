"""Public decomposition API: the primary SI specification uses 13 equal weights."""
import numpy as np
from .decomposition_centered import decompose as _centered, components, seasonal_template
from .decomposition_causal import decompose as _causal
from .download_pdo import load_data


def centered(y, split=1500, window=13, seasonal_period=12):
    return _centered(y, split=split, window=window, seasonal_period=seasonal_period)


def causal(y, split=1500, window=13, seasonal_period=12):
    return _causal(y, split=split, window=window, seasonal_period=seasonal_period)


def prepare_data(window=13, seasonal_period=12):
    """Use the same finite training targets and forecast origins for both filters."""
    dates, y = load_data()
    a, pattern_a = centered(y, window=window, seasonal_period=seasonal_period)
    b, pattern_b = causal(y, window=window, seasonal_period=seasonal_period)
    targets = np.array([t for t in range(60, 1500)
                        if np.isfinite(a[t-60:t+1]).all()
                        and np.isfinite(b[t-60:t+1]).all()])
    origins = np.array([t for t in range(1559, len(y)-6)
                       if np.isfinite(a[t-59:t+1]).all()
                       and np.isfinite(b[t-59:t+1]).all()
                       and np.isfinite(a[t+1:t+7]).all()])
    return dict(dates=dates, y=y, centered=a, causal=b, targets=targets,
                origins=origins, truth=np.stack([y[t+1:t+7] for t in origins]),
                pattern_centered=pattern_a, pattern_causal=pattern_b)
