# Data and source attribution

## PDO observations

The frozen input is the [NOAA NCEI ERSST version 5 PDO monthly index](https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat), retrieved on 2026-09-18. `data/ersst.v5.pdo.snapshot.dat` preserves the downloaded source; `data/pdo_monthly.csv` contains January 1854–December 2020. Retrieval metadata and SHA-256 checksums are in `data/provenance.json`. This is a retrospective snapshot, not an authenticated publication-era data vintage.

`data/qin_table1_reported.csv` transcribes the monthly SGRU, GRU and ARIMA scores at leads 1–6 from Qin et al.'s Table 1. Those scores are published reference values, not outputs of this reconstruction.

## Original publication

Qin, M., Du, Z., Hu, L., Cao, W., Fu, Z., Qin, L., Wu, S., and Zhang, F. (2022). Deep Learning for Multi-Timescales Pacific Decadal Oscillation Forecasting. Geophysical Research Letters, 49, e2021GL096479. [Article and Supporting Information](https://doi.org/10.1029/2021GL096479).

The original paper, original SI, full-text extraction files, and page screenshots are not redistributed in this export. Evidence locations and short methodological quotations remain in the manuscript audit. Readers should obtain the publication and SI from the source. The independently written Comment and its own supporting information are included.

## Software and outputs

The audited decomposition implementation is [statsmodels 0.14.2 seasonal.py](https://github.com/statsmodels/statsmodels/blob/v0.14.2/statsmodels/tsa/seasonal.py). The copied full library source dump is omitted; the diagnostic can regenerate it from the installed library.

Saved predictions, metrics, checkpoints, figures, and repeated-seed results are outputs of the independent reconstruction. CPU dependencies are pinned in `requirements.txt`; the environment used for the saved CUDA runs is recorded in each result directory's `compute/cuda_environment.json`. Different hardware/software can produce different optimization trajectories.

This folder is a local preparation package; it does not assert that a public GitHub repository or permanent research archive already exists.
