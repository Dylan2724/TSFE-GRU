# Checkpoints by model

Each directory contains 30 PyTorch files. Load with
`torch.load(path, map_location='cpu', weights_only=True)`.

Each file contains `model`, `seed`, `state_dicts`, and `scalers`. The `raw`
pathway is used by plain GRU; `T`, `S`, and `R` are used by the three-pathway
models. Each pathway is an independent one-layer, ten-unit GRU with a linear
one-step readout. Scalers contain the training-only minimum (`low`) and
range (`span`), used to map to [-1, 1].

EWMA source checkpoints use historical `causal_*` keys. The export renames
only the keys to `T/S/R`; tensors and scalers are checked against the originals.
Expanding preprocessing shares `causal/` weights and the endpoint intervention
shares `centered/` weights, so neither has a separate checkpoint directory.

Original checkpoints and per-epoch loss logs remain in their `results*`
families. Saved weights came from the recorded legacy CUDA environment;
CPU retraining is a reference workflow, not a promise of identical weights.
