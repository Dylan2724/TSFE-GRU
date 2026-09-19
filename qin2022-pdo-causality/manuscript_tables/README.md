# Numerical tables for Supporting Information

Generated with `python tools/build_release.py --tables-only`. CSV files retain
full precision and separate means, standard deviations and interval endpoints.
Round to three decimals only when typesetting.

| File | Content and source |
|---|---|
| `table_S1.csv` | Primary R, expanding and plain GRU; Qin reported SGRU reference |
| `table_S2.csv` | Centered–causal differences; paired seed and 24-month time-block inference |
| `table_S3.csv` | Three filter/season interpretations scored on 421 common origins |
| `table_S4.csv` | Centered, causal and expanding RMSE/MAE |
| `table_S5.csv` | Persistence, AR, ARIMA(6,0,5), and component-wise AR correlations |
| `table_S6.csv` | EWMA metrics and centered–EWMA differences/inference |
| `table_S7.csv` | Centered–causal R intervals for 12/24/60-month blocks |
| `table_S8.csv` | Paired seed bootstrap, Wilcoxon and paired t-tests |
| `table_S9.csv` | Same centered networks before/after endpoint carry-forward intervention |

Tables S1–S9 follow the numerical organization of the revised supplementary
material. The shorter-filter experiment uses `period=6`, giving seven centered
coefficients with half endpoint weights; it is not a six-point rectangular
centered filter. Its two seasonal interpretations are separate sensitivities.

Seed intervals describe training randomness on this record. Time-block
intervals condition on the fitted networks and observed climate record.
Reported Qin scores have no imputed 30-seed uncertainty or paired p-values.
