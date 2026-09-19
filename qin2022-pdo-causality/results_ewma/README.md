# Causal EWMA robustness experiment

Completed: 30 paired seeds, 100 epochs, three independent GRU pathways per seed. Alpha was fixed at 1/7 by the 13-point comparison, not selected using test performance. See `config.json` and `compute/cuda_environment.json` for the filter, initialization, training environment, and timing.

The limiting EWMA has mean observation age 6 months and white-noise variance gain 1/13; its full frequency response differs from the trailing average. Finite records initialize at the first observation of each split and discard the first 12 outputs. Seasonality and component scaling use training observations only.

All 1,422 training targets, 421 forecast origins, initial weights, and shuffled-batch permutations match the primary comparison. `manuscript/build_v1_assets.py` verifies pairing and recomputes all 180 lead-by-seed metric rows from saved predictions. Correlation recomputation in float64 differs from vectorized float32 scoring by at most approximately 2.7e-7. Future perturbations are checked by `experiments/ewma_robustness.py::data`.

`summary.csv` gives per-seed score means, SD, and seed-bootstrap intervals. `significance.csv` gives centered-minus-EWMA R and EWMA-minus-centered errors, paired seed tests and 24-month time-block intervals. `block_length_sensitivity.csv` retains all 12/24/60-month block results. Seed inference and time inference describe different uncertainties; neither authenticates the original Qin implementation.

Preparation and finishing use the main Python environment; training uses the existing CUDA environment documented in `compute/cuda_environment.json`. Run the preparation only into a fresh output directory: the script refuses to overwrite an existing trained package. The sequence is `experiments/ewma_robustness.py prepare`, the existing `experiments/grouped_cuda_core.py` runner on `results_ewma/compute`, and `experiments/ewma_robustness.py finish`. Check the runner's CLI help for its package argument. No final checkpoint was selected by test score.
