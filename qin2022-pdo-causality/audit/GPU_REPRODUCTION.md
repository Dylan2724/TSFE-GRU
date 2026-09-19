# Independent GRU batching and exact execution provenance

The delivered complete experiments use a mathematically equivalent block-diagonal packing of 210 independent GRUs (30 seeds × seven pathways). Each group has one scalar input, ten hidden units and one scalar output. Cross-group input/recurrent weights start at zero and their gradients are masked to zero before every RMSprop update; weight decay is zero. There is no parameter sharing, no dropout and no cross-group normalization. Hidden states start at zero for every batch. The summed loss is the sum of each network's batch-mean L1, so each group's gradient has the same scale as training it alone. The batch size is 32 **per network**.

The representation is a computational packing, not a 2100-unit jointly trained model. Unpacked checkpoints are ordinary single-layer `nn.GRU(1,10)` networks and are used by the CPU forecast functions. The native independent-GRU CUDA comparison covers ten optimizer steps and compares forward outputs plus all updated parameters. `grouped_equivalence.json` records the numerical errors (approximately 6e-8 output and 2e-6 weights), well within float32 numerical variation. TF32 is disabled; deterministic algorithms and CUBLAS_WORKSPACE_CONFIG=:4096:8 are enabled.

An additional full-100-epoch independence check changes only the seasonal/residual data between the two six-point families. All parameters in the 90 unaffected trend and plain-GRU networks remain exactly identical (maximum difference 0); see `group_independence.json`. This directly verifies that information and gradients do not cross the packed network groups.

Preparation and inference environment: Python 3.12.7, PyTorch 2.12.1+cpu, NumPy 1.26.4. The existing user environment used for training is Python 3.7.1, PyTorch 1.10.0+cu113, CUDA 11.3, NVIDIA RTX A5500 Laptop GPU. These environments were used without changing installed packages. Details, cuDNN version and times are in each result family's `environment.json` and `compute/cuda_environment.json`.

## Reproduce in a new output directory

In the main analysis environment:

```powershell
python experiments/run_grouped.py prepare --family literal --output rerun_literal
```

In a CUDA-enabled PyTorch environment compatible with `grouped_cuda_core.py`:

```powershell
python experiments/grouped_cuda_core.py --validate audit
python experiments/grouped_cuda_core.py --package rerun_literal/compute
```

Then return to the main analysis environment:

```powershell
python experiments/run_grouped.py finish --output rerun_literal
python experiments/compare_centered_causal.py --results rerun_literal
```

Use `--family window6` or `--family season12` for the six-point/six-phase and six-point/twelve-phase sensitivities. Each family uses all 30 seeds and all 100 epochs. `prepare` stores initial parameters, normalized training series, exact training target indices and all batch permutations. `finish` reconstructs ordinary per-network checkpoints and predictions. The saved input packages permit exact reruns in the same CUDA environment without regenerating randomness. Changing a backend can alter long neural optimization trajectories even when each operation is mathematically equivalent; this is why the delivered 30-seed statistics never mix CPU and CUDA trajectories.

For the legacy CUDA environment, the official archived installation guidance is at https://pytorch.org/get-started/previous-versions/ (v1.10.0, CUDA 11.3). The published conda command is `conda install pytorch==1.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge`; use a separate environment, not the main analysis environment. Installing an old environment is unnecessary for inspecting the saved results or running the provided CPU reference implementation.

## Backend sensitivity

The CPU runs completed before switching execution are retained under `audit/cpu_reference/`. They serve as an independent implementation/backend check, not additional random seeds. `backend_comparison.csv` compares their available matching seed/lead scores with complete CUDA results. Floating-point differences can accumulate during 100 epochs of L1/RMSprop optimization, so seed-by-seed weight equality is not claimed between CPU PyTorch 2.12 and CUDA PyTorch 1.10.
