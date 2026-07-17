TSFE-GRU
========

TSFE-GRU is a Python project for neural-network-based time-series forecasting.
The forecasting workflow decomposes an input time series into trend, seasonal,
and residual components, trains neural networks for each component, and combines
the component forecasts for multi-step prediction.

Main files
----------

- NN_forecasting.py: End-to-end decomposition forecasting script.
- NN_train.py: Model training, prediction, saving, and loading helpers.
- TSFE.py: Time-series feature extraction network.
- eval.py: Forecast evaluation metrics.

Expected project folders
------------------------

- 101_Data/: Input data folder. The default script expects
  101_Data/monthly_PDO.csv with a column named Value.
- 102_Model/: Trained model checkpoints are written here.
- 103_Result/: Prediction CSV files and metric logs are written here.
- src/: Utility modules required by the scripts, including util.py,
  model.py, ts_loader.py, and ts_decompose.py.

Dependencies
------------

The scripts require Python 3 and the following packages:

- numpy
- pandas
- scikit-learn
- torch

Install the dependencies in your Python environment before running the project.

Usage
-----

Place the input CSV file in 101_Data/ and run:

    python NN_forecasting.py

By default the script uses a 60-step lag window, GRU models for trend and
seasonal components, TSFE for the residual component, and a 12-step forecast
horizon. You can edit the parameters in main() in NN_forecasting.py.

Notes
-----

This repository does not include generated model checkpoints or result files.
Those outputs are produced when the forecasting script is run locally.
