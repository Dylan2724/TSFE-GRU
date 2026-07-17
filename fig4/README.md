# Figure 4: Physical diagnostics

Run the plotting script from this folder:

```bash
python plot_fig4_physical_diagnostics.py
```

The script reads the four CSV files in this folder and writes:

- `GRL_physical_diagnostics_main_figure.png`
- `GRL_physical_diagnostics_main_figure.pdf`
- `GRL_physical_diagnostics_main_figure.tif`

Input data files:

- `lead_lag_correlations.csv`: Lead-lag correlations between Nino3.4 and PDO/IPO.
- `error_amplitude_correlations.csv`: Correlations between absolute forecast error and target-month absolute Nino3.4 amplitude.
- `spring_summer_summary.csv`: MAM-JJA skill and ENSO-coupling contrasts.
- `pdo_npi_lead_lag_correlations.csv`: Lead-lag correlations between PDO and NPI.
