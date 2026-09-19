"""Recursive inference: only the initial observed history is accepted."""
import numpy as np
from .models import GRUPath
from .model_sgru import recursive_forecast


def forecast_paths(checkpoint, histories, lows=None, spans=None):
    keys = ['raw'] if checkpoint['model'] == 'plain_gru' else ['T', 'S', 'R']
    predictions = []
    for j, key in enumerate(keys):
        scale = checkpoint['scalers'][key]
        lo = scale['low'] if lows is None else lows[:, j, None]
        span = scale['span'] if spans is None else spans[:, j, None]
        net = GRUPath()
        net.load_state_dict(checkpoint['state_dicts'][key])
        prediction = recursive_forecast(net, (histories[:, :, j]-lo)*2/span-1)
        predictions.append((prediction+1)*span/2+lo)
    paths = np.stack(predictions, axis=-1)
    return paths.sum(axis=-1), paths


__all__ = ['recursive_forecast', 'forecast_paths']
