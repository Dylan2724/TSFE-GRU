# Supporting Information for the Comment on Qin et al. (2022)

## S1. Scope, data, and reconstruction choices

The primary specification is the original article and its Supporting Information, including embedded mathematical expressions. The monthly trend formula states k=6 and m=2k+1, hence m=13. Calendar-month seasonal means are estimated from detrended training data and centered to sum to zero. The primary experiment implements this literal specification. It is an independent reconstruction, not an authenticated rerun of the authors’ original code. Locally available working scripts had been modified, so they cannot establish the authors’ exact implementation.

The frozen NOAA ERSSTv5 PDO snapshot was retrieved on September 18, 2026. The analysis retains January 1854–December 2020, with 1,500 training and 504 testing observations. The processed input SHA-256 is `b3740cd1848208a8937521794688919551df2cd4986a9cfb30fe75c2450e50be`; raw-source hash and retrieval metadata are in `data/provenance.json`. The snapshot differs from the available local historical file in 28 months, by at most 0.02 index units. Neither file establishes the exact publication-era vintage. The paper explicitly dates its SST record through August 2020, but its final PDO month is less explicit. A cutoff sensitivity is retained in `results/paper_cutoff_sensitivity.csv`.

Settings directly specified by the paper or its Supporting Information are the train–test years, additive decomposition, training-derived testing seasonality, 60-month history, three separate GRU pathways, one hidden layer and 10 units per pathway, batch size 32, L1 loss, RMSprop, one-step output, and recursive forecasting. A linear readout maps the final hidden state to the component prediction.

Additional reconstruction choices are 100 epochs, learning rate 0.001, RMSprop momentum 0.9, shuffled batches, and component-wise min–max scaling to [-1,1]. These choices were inherited from local working scripts and are not verified publication settings. No seed or checkpoint was chosen by test performance. Final-epoch models for seeds 0–29 are retained. Unlike the modified local scripts, primary A/B scalers and seasonal templates use training observations only; the original local files were preserved.

## S2. Decomposition and origin availability

The audited statsmodels 0.14.2 signature is:

```python
seasonal_decompose(x, model='additive', filt=None, period=None,
                   two_sided=True, extrapolate_trend=0)
```

The primary centered trend is equivalent to the trend returned by:

```python
seasonal_decompose(block, model='additive', period=12,
                   filt=np.ones(13)/13, two_sided=True,
                   extrapolate_trend=0).trend
```

This operation is applied separately to training and testing blocks. Seasonal means are then explicitly estimated from the training block and transferred to testing. Calling `period=13` without a filter gives the same trend, but its default seasonal cycle is not used. The separate calendar-month seasonal estimator avoids confusing filter width with seasonal period.

In Experiment A, T_t has coefficient 1/13 at each offset -6,…,+6; future observations carry total weight 6/13. In Experiment B, T_t has coefficient 1/13 at each offset -12,…,0. Residuals are always R_t=y_t-T_t-S_t. A future-perturbation diagnostic and unit-impulse response verify the actual dependency, including the absence of future influence in B.

For Experiment C, the available raw prefix through each origin is the only input to preprocessing. A trailing trend is computed, the seasonal template is re-estimated from that prefix, and component min/max values are updated. The most recent 60 normalized component values are passed to the frozen B networks; their recursively predicted components are transformed back with that origin’s scaling parameters. Neither future values nor future extrema enter this calculation. Changing normalization while retaining network weights can itself change the input distribution. C tests an available-information procedure, rather than isolating the trend filter alone.

All experiments are conditional on a retrospective PDO series. They do not audit historical SST revisions, EOF estimation, release delays, or index vintages. “Causal” here means dependence only on index observations through the forecast origin; it does not mean causal inference about climate mechanisms.

## S3. Forecast generation, alignment, and baselines

For each component, the network predicts one value from 60 inputs. That prediction is appended to the input window for the next lead, through lead six. The component prediction functions do not accept future targets. Aggregated forecasts are compared with the raw, unnormalized PDO index.

Primary A/B share 1,422 training targets at integer indices 72–1493, where January 1854 has index zero. They share 421 testing origins from December 1984 through December 2019. This mask requires complete 60-month component histories and all six target dates within the retained centered-decomposition range. First lead-one target: January 1985. Last lead-six target: June 2020. Consequently, these scores do not cover every month of the nominal testing block. All baseline comparisons in the main text use these same origins.

Persistence repeats the last observed index. The plain GRU uses the same architecture, optimization, and common sample dates as an individual pathway. AR selects an intercept-containing AR(p) model by training-only BIC over p=1,…,60. The separate ARIMA baseline uses the order (6,0,5) specified in the original Supporting Information, fits parameters only on training data, and updates its state with observed data through each origin without refitting coefficients. Component-wise AR (SAR) selects p=1,…,12 separately for T, S, and R and aggregates recursive forecasts. Deterministic baselines are evaluated once, not counted as 30 independent realizations.

An additional operational evaluation starts at December 1978 using observed pre-1979 history, with lead-specific valid target masks through December 2020. It has 504 lead-one and 499 lead-six pairs. Its results are stored separately in `results/operational/`; they must not be subtracted from the main centered scores because their dates differ.

## S4. Uncertainty and comparisons

R denotes Pearson correlation; RMSE and MAE are in raw PDO-index units. Each score is calculated separately for each seed before averaging. Reported standard deviations quantify training randomness on this fixed record. Paired seeds use common initializations and shuffled-batch permutations within each controlled A/B comparison.

Paired seed bootstrap intervals use 10,000 resamples. Wilcoxon signed-rank and paired t-tests compare per-seed differences. Holm adjustment covers the 18 lead-by-metric tests separately for each comparator and test family. Seed tests are conditional on the same climate record; 30 seeds are not 30 independent climate histories. All 18 primary A/B Wilcoxon adjusted p-values are 3.35×10^-8. The main text emphasizes effect sizes and time-block intervals rather than interpreting these small p-values as climate-sample certainty.

Time uncertainty uses 2,000 paired circular moving-block resamples of forecast origins, primarily with 24-month blocks and sensitivities of 12 and 60 months. Each resample uses identical origin indices across methods, leads, and seeds. Metrics are recomputed for every seed and then averaged; the 2.5th and 97.5th percentiles give pointwise intervals. These intervals are not simultaneous confidence bands and condition on the fitted models and chosen record. They do not include uncertainty from training-climate sampling, data-vintage selection, or unreported author settings. The 60-month sensitivity addresses the long overlap among input windows, without claiming that any chosen block length fully captures decadal dependence.

Positive differences indicate a centered advantage: ΔR=R_A-R_B, ΔRMSE=RMSE_B-RMSE_A, and ΔMAE=MAE_B-MAE_A. For the primary m=13 comparison, changing from centered to trailing weights introduces a six-month shift while preserving the filter’s magnitude response. It also changes the components, their seasonal estimates, and the learning problem. Thus, these differences measure sensitivity to enforcing an information constraint, rather than a uniquely identified contribution to Qin et al.’s published scores.

## S5. Alternative filter interpretation and algebraic diagnostic

Passing `period=6` with the default filter does not implement the stated m=2k+1, k=6 equation. It gives

\[
T_s=\frac{y_{s-3}+2y_{s-2}+2y_{s-1}+2y_s+2y_{s+1}+2y_{s+2}+y_{s+3}}{12}.
\]

The seven weights reflect the centered moving average for an even period. Their positive-offset sum is 5/12. Merely setting `two_sided=False` shifts these same seven weights to offsets -6,…,0; it does not produce six equal trailing weights. Sensitivity B therefore explicitly averages six observations through the current month. Two seasonal interpretations, six phases and 12 calendar months, are tested, with 30 seeds and 100 epochs each.

Adjacent centered trends satisfy

\[
12(T_s-T_{s-1})=y_{s+3}+y_{s+2}-y_{s-3}-y_{s-4}.
\]

For L=1,2,3, set s=t+L-3 to obtain

\[
y_{t+L}=12(T_s-T_{s-1})+y_{s-3}+y_{s-4}-y_{t+L-1}.
\]

The first recovery uses observed y_t; later recoveries use the previously recovered values. Every trend time label is at or before t. Thus, this alternative representation algebraically encodes the next three observations, while the literal m=13 representation encodes six, as shown in the main text. The diagnostic receives only labeled historical trend and raw histories and attains errors near floating-point precision. It is explicitly excluded from admissible forecast baselines.

The six-point families originally have 431 valid origins and 1,432 training targets. Cross-interpretation figures and Table S3 below recompute testing scores on the 421 origins shared with the primary experiment. The training masks still differ between filter-width families; A/B comparisons within each family retain common training masks. Closer agreement of a sensitivity curve with Table 1 does not identify the original code.

## S6. Fixed-model endpoint intervention

For each primary centered-trained model, keep weights, training scalers, and the training-derived seasonal template fixed. At origin t, the final fully available centered trend is T_(t-6). Carry it forward through t, replace only these six trend inputs, and recompute their residuals from observed raw values. All earlier trend inputs already use only observations through t. This implements one endpoint option discussed in the original Supporting Information. The resulting six-month mean correlation is 0.309. This intervention removes future input dependence without refitting weights but induces a train–inference distribution change, so its loss of skill is not a pure mechanistic attribution.

## S7. Computational reproducibility

The full runs comprise 630 independent networks across three filter/seasonal families, each with 30 seeds and seven networks per seed: three centered pathways, three causal pathways, and a plain GRU. Expanding predictions reuse causal models. Networks were trained in block-diagonal CUDA batches, with cross-model weights and gradients masked to zero and no parameter sharing. The batch loss sums each independent model’s mean L1 loss. This preserves independent optimization while allowing joint execution.

Training used Python 3.7.1, PyTorch 1.10.0+cu113, CUDA 11.3, cuDNN 8200, and an NVIDIA RTX A5500 Laptop GPU. Initialization and batch permutations were prepared with PyTorch 2.12.1 on CPU; saved weights were evaluated as ordinary independent GRUs with that CPU version. Deterministic settings were used and TF32 was disabled. Exact environment and training artifacts accompany the package. GPU implementation checks against individual models and cross-group independence checks are retained in `audit/`. Incomplete CPU reference runs are excluded from final 30-seed statistics; they do not establish bitwise equivalence of long training trajectories across backends.

Twelve causality and inference tests passed in the completed analysis. Checkpoints for seeds 0, 14, and 29 in each family were reconstructed and their forecasts checked against stored predictions. See `audit/verification.json` for the completed artifact audit. The manuscript figure and tables can be regenerated without retraining by running `python manuscript/build_manuscript_assets.py` from the package directory. References for the original paper, textbook, software documentation, and data appear in the main manuscript.

<!-- GENERATED_TABLES -->

## S8. Numerical results

Tables below are generated directly from the completed result files. ± denotes the sample standard deviation across 30 seeds; block intervals refer to time resampling, not seed variability.

### Table S1. Primary correlations on 421 matched origins

| Lead | Qin reported | Centered | Causal | Expanding | Plain GRU |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.949 | 0.912 ± 0.004 | 0.857 ± 0.007 | 0.857 ± 0.006 | 0.859 ± 0.008 |
| 2 | 0.964 | 0.890 ± 0.008 | 0.699 ± 0.019 | 0.699 ± 0.020 | 0.719 ± 0.022 |
| 3 | 0.944 | 0.895 ± 0.009 | 0.566 ± 0.037 | 0.566 ± 0.037 | 0.614 ± 0.037 |
| 4 | 0.822 | 0.894 ± 0.009 | 0.466 ± 0.054 | 0.469 ± 0.055 | 0.545 ± 0.052 |
| 5 | 0.725 | 0.872 ± 0.011 | 0.385 ± 0.077 | 0.390 ± 0.077 | 0.491 ± 0.075 |
| 6 | 0.645 | 0.848 ± 0.016 | 0.310 ± 0.104 | 0.319 ± 0.102 | 0.447 ± 0.097 |

### Table S2. Centered–causal differences and 95% time-block intervals

Intervals use 24-month blocks. Error differences are causal minus centered.

| Lead | ΔR [95% CI] | ΔRMSE [95% CI] | ΔMAE [95% CI] |
|---:|---:|---:|---:|
| 1 | 0.055 [0.043, 0.077] | 0.117 [0.100, 0.138] | 0.099 [0.082, 0.118] |
| 2 | 0.191 [0.146, 0.266] | 0.291 [0.249, 0.342] | 0.240 [0.203, 0.283] |
| 3 | 0.330 [0.246, 0.458] | 0.425 [0.361, 0.501] | 0.344 [0.288, 0.411] |
| 4 | 0.428 [0.312, 0.604] | 0.485 [0.404, 0.578] | 0.390 [0.321, 0.472] |
| 5 | 0.487 [0.354, 0.682] | 0.483 [0.397, 0.581] | 0.393 [0.317, 0.485] |
| 6 | 0.538 [0.385, 0.743] | 0.467 [0.373, 0.569] | 0.375 [0.294, 0.468] |

### Table S3. Filter interpretations: centered R on 421 common testing origins

| Lead | Literal SI: m=13, S=12 | period=6, S=6 | period=6, S=12 |
|---:|---:|---:|---:|
| 1 | 0.912 ± 0.004 | 0.948 ± 0.002 | 0.947 ± 0.002 |
| 2 | 0.890 ± 0.008 | 0.961 ± 0.003 | 0.958 ± 0.004 |
| 3 | 0.895 ± 0.009 | 0.949 ± 0.011 | 0.948 ± 0.010 |
| 4 | 0.894 ± 0.009 | 0.827 ± 0.019 | 0.826 ± 0.018 |
| 5 | 0.872 ± 0.011 | 0.702 ± 0.036 | 0.701 ± 0.037 |
| 6 | 0.848 ± 0.016 | 0.572 ± 0.101 | 0.570 ± 0.103 |

### Table S4. Primary absolute errors

| Lead | Model | RMSE ± SD | MAE ± SD |
|---:|---|---:|---:|
| 1 | SGRU-centered | 0.465 ± 0.010 | 0.370 ± 0.008 |
| 1 | SGRU-causal | 0.582 ± 0.014 | 0.468 ± 0.010 |
| 1 | SGRU-rolling | 0.579 ± 0.011 | 0.467 ± 0.009 |
| 2 | SGRU-centered | 0.526 ± 0.019 | 0.423 ± 0.016 |
| 2 | SGRU-causal | 0.817 ± 0.029 | 0.663 ± 0.025 |
| 2 | SGRU-rolling | 0.811 ± 0.024 | 0.657 ± 0.021 |
| 3 | SGRU-centered | 0.530 ± 0.027 | 0.424 ± 0.022 |
| 3 | SGRU-causal | 0.955 ± 0.043 | 0.768 ± 0.036 |
| 3 | SGRU-rolling | 0.947 ± 0.037 | 0.760 ± 0.030 |
| 4 | SGRU-centered | 0.554 ± 0.038 | 0.446 ± 0.031 |
| 4 | SGRU-causal | 1.039 ± 0.056 | 0.836 ± 0.049 |
| 4 | SGRU-rolling | 1.029 ± 0.047 | 0.827 ± 0.040 |
| 5 | SGRU-centered | 0.617 ± 0.052 | 0.497 ± 0.045 |
| 5 | SGRU-causal | 1.099 ± 0.068 | 0.890 ± 0.059 |
| 5 | SGRU-rolling | 1.089 ± 0.057 | 0.879 ± 0.050 |
| 6 | SGRU-centered | 0.686 ± 0.076 | 0.555 ± 0.064 |
| 6 | SGRU-causal | 1.153 ± 0.079 | 0.930 ± 0.071 |
| 6 | SGRU-rolling | 1.140 ± 0.067 | 0.917 ± 0.060 |

### Table S5. Baseline correlations on the primary common origins

| Lead | Persistence | AR | ARIMA(6,0,5) | SAR-centered | SAR-causal |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.870 | 0.871 | 0.873 | 0.917 | 0.870 |
| 2 | 0.740 | 0.739 | 0.746 | 0.894 | 0.741 |
| 3 | 0.643 | 0.640 | 0.652 | 0.895 | 0.644 |
| 4 | 0.585 | 0.582 | 0.595 | 0.893 | 0.581 |
| 5 | 0.541 | 0.537 | 0.549 | 0.881 | 0.535 |
| 6 | 0.510 | 0.505 | 0.512 | 0.867 | 0.490 |
<!-- EWMA_ADDENDUM -->

## S9. Prespecified EWMA robustness check

The additional causal trend follows T_s=αy_s+(1−α)T_(s−1), with α=1/7 fixed before fitting. Its limiting weights have mean age (1−α)/α=6 months and white-noise variance gain α/(2−α)=1/13, matching the 13-point trailing average in those two summaries, not at every frequency. Initialize with the first observation of each training/testing block and discard the first 12 outputs. This finite-start initialization is causal but differs from the limiting filter. Seasonal means and scaling are fitted only on training data. The same 1,422 targets, 421 origins, initial weights, and batch permutations as the primary comparison are retained. Future-perturbation tests alter observations after three origins and verify exactly unchanged available components.

Ninety independent component networks (30 seeds × 3 pathways) were trained for 100 epochs. Full predictions and checkpoints are in `results_ewma/`; the prepare/finish script is `experiments/ewma_robustness.py`, with the same grouped CUDA training runner as the primary experiment. Metrics are scored per seed before averaging. Bootstrap procedures and multiplicity conventions follow S4.

### Table S6. EWMA scores and centered-minus-EWMA correlation differences

| Lead | R ± SD | RMSE ± SD | MAE ± SD | ΔR [24-month block 95% CI] |
|---:|---:|---:|---:|---:|
| 1 | 0.857 ± 0.005 | 0.579 ± 0.010 | 0.467 ± 0.009 | 0.054 [0.041, 0.076] |
| 2 | 0.705 ± 0.016 | 0.805 ± 0.020 | 0.654 ± 0.018 | 0.185 [0.140, 0.259] |
| 3 | 0.589 ± 0.029 | 0.929 ± 0.030 | 0.747 ± 0.026 | 0.306 [0.226, 0.431] |
| 4 | 0.514 ± 0.040 | 1.000 ± 0.041 | 0.804 ± 0.037 | 0.380 [0.272, 0.537] |
| 5 | 0.456 ± 0.052 | 1.051 ± 0.055 | 0.850 ± 0.048 | 0.416 [0.299, 0.581] |
| 6 | 0.410 ± 0.063 | 1.092 ± 0.070 | 0.882 ± 0.061 | 0.438 [0.310, 0.611] |
