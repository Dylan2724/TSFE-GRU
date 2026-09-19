import torch
from torch import nn

class GRUPath(nn.Module):
    def __init__(self, hidden=10):
        super().__init__()
        self.gru = nn.GRU(1, hidden, num_layers=1, dropout=0, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x):
        _, hidden = self.gru(x)  # zero hidden state for each independent window
        return self.output(hidden[-1])

@torch.no_grad()
def recursive_forecast(model, normalized_history, horizon=6):
    """No observations/targets argument: later leads consume predictions only."""
    model.eval()
    x = torch.as_tensor(normalized_history, dtype=torch.float32)
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    predictions = []
    for _ in range(horizon):
        prediction = model(x)
        predictions.append(prediction[:, 0].numpy())
        x = torch.cat((x[:, 1:], prediction.unsqueeze(-1)), dim=1)
    import numpy as np
    return np.stack(predictions, axis=1)
