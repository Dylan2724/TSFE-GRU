import random
import numpy as np
import torch
from .model_sgru import GRUPath

def fit_path(series, target_indices, seed, epochs=100, lr=0.001,
             batch_size=32, lag=60, momentum=0.9):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    series = np.asarray(series)
    # Scaler has access exclusively to the finite TRAINING prefix supplied here.
    lo, hi = np.nanmin(series), np.nanmax(series)
    span = max(hi-lo, 1e-12)
    normalized = (series-lo)*2/span-1
    x = np.stack([normalized[t-lag:t] for t in target_indices])[:, :, None]
    y = normalized[target_indices, None]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    model = GRUPath()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, momentum=momentum)
    criterion = torch.nn.L1Loss()
    # Common random numbers: same seed = same initialization and batch order in A/B.
    generator = torch.Generator().manual_seed(seed+100000)
    losses = []
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(indices)
        losses.append(total/len(x))
    return model, float(lo), float(span), losses
