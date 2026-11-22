This repository contains the PyTorch implementation of the TSFE branch and the figure materials for a study of monthly Pacific Decadal Oscillation (PDO) and unfiltered Tripole Index (TPI) hindcasts at lead times of 1–12 months. The study uses the monthly TPI to represent Pacific basin-scale SST variability.

## Repository contents

| File | Description |
| --- | --- |
| `TSFE.py` | Implements the TSFE branch. It divides a 60-month input sequence into ten consecutive 6-month windows and combines their features to produce a scalar prediction. |
| `figure1.pptx` | PowerPoint schematic of the two-branch TSFE-GRU architecture. |
| `figure2.py` | Plots hindcast correlation and root mean square error (RMSE) by lead time, including comparisons with persistence, a 12-lag autoregressive model, and published PDO benchmarks. |
| `figure3.py` | Plots seasonal hindcast correlations for PDO and TPI by calendar month and lead time, together with differences between periods and between indices. The figure labels the TPI as “IPO.” |
| `figure4.py` | Compares changes in TPI hindcast correlation at leads of 7–12 months across five choices of the boundary between two 20-year periods. It shows results for both unfiltered and linearly detrended TPI alongside an El Niño and La Niña event timeline. |
| `figure5.py` | Shows how PDO and TPI relate to Niño 3.4, how hindcast errors vary with ENSO amplitude, how skill and ENSO coupling differ between spring and summer, and how PDO relates to the North Pacific Index (NPI). |
