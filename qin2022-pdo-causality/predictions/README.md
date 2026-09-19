# Predictions by model

Each model directory contains seeds 00–29 in compressed NPZ format.
Use `numpy.load(path, allow_pickle=False)`.

| Key | Meaning |
|---|---|
| `y_pred` | Raw-index forecasts, shape (421 origins, 6 leads) |
| `y_true` | Observed raw-index targets on the same origins and leads |
| `origins` | Zero-based month indices in the 2,004-month snapshot |
| `origin_dates` | Month labels; the month is observed before issuing the forecast |
| `components` | Centered/causal pathway forecasts (421, 6, 3), ordered T/S/R |

`centered`, `causal`, `plain_gru`, `expanding`, and `ewma` are separate views of
the archived completed experiments. Export checks compare arrays exactly.
The complete source-key mapping is `verification/artifact_mapping.json`.
Original combined prediction archives remain under `results*/predictions/`
so historical scripts retain their input paths.

Expanding preprocessing uses the causal model's frozen weights. It updates
trend/seasonality/scalers from each available prefix and does not retrain monthly.
