# Method audit

## Sources and priority

The user-supplied PDF and Supporting Information are the primary specification. Extracted text is retained in this directory; the Table 1 page was rendered and checked. The supplied NN_forecasting_00.py and its imports are modified working code, not an authenticated author release. No author code repository was identified in the paper's availability statement.

- Paper: https://doi.org/10.1029/2021GL096479 (sections 2.1, 2.2.3, 2.3; Table 1).
- statsmodels API: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html
- statsmodels implementation: https://www.statsmodels.org/stable/_modules/statsmodels/tsa/seasonal.html
- Frozen NOAA retrieval: ../data/provenance.json

## Confirmed settings

| Setting | Evidence | Implementation |
|---|---|---|
| Train 1854–1978; test 1979–2020 | Main paper 2.2.3 | Exact date split at January 1979; 1500 training months |
| Split before decomposition | Main paper 2.2.3 | Separate train/test decomposition in A/B |
| Additive components | SI Text S1 | y=T+S+R; scores against raw y |
| Monthly MA parameter | SI embedded formula says m=2k+1, k=6; user clarified SI takes priority | Primary: 13 centered / 13 trailing equal weights, with 12 calendar seasonal phases. Six-point families are sensitivity experiments. |
| Drop endpoints | SI Text S1 | No interpolation or extrapolation; common valid date masks |
| Test seasonal from training | SI Text S1 | Fixed train-derived phase template for A/B |
| History 60, hidden layer 1, units 10, output 1 | Paper and SI Table S1 | Three independent GRUPath networks |
| Batch 32, L1, RMSprop | Main paper 2.2.3 | Implemented directly |
| Recursive multistep | Main paper 2.3 | Append prediction only; no target array in forecast function |
| R/RMSE/MAE | Main paper, Table 1 | Raw unnormalized index units |

## Changes reversed or corrected

- NN_forecasting_00.py imports ts_decompose_modified1, a custom trailing implementation applied to the whole input before the split. It also uses freq=3. Neither is the requested monthly method. The primary A uses the literal SI 13-point centered filter and date-first split; the six-point sensitivities restore centered period=6 under the initial task/local-wrapper interpretation.
- The custom modified seasonal routine uses the complete detrended record, so even a trailing trend in that script does not make the full preprocessing causal. A/B use training-only seasonal estimation.
- The supplied code fits MinMaxScaler on all data before dividing samples. All main comparisons fit scalers on the training prefix only. We deliberately isolate decomposition from normalization leakage. This is a controlled reconstruction, not a bit-for-bit rerun of the supplied script.
- divideTrainTest uses a 0.75 ratio after preprocessing. We use calendar dates, preserving 1854–1978 exactly.
- The local sample generator omits the final otherwise valid window. We use explicit timestamp masks and keep all valid windows.
- Existing CSVs and model checkpoints in the user's project are not reused as evidence for these experiments.

## Unresolved publication details and explicit choices

1. **Window and seasonality ambiguity (critical).** Reading embedded Office Math, which python-docx paragraph.text omits, reveals the SI formula T[t]=(1/m) sum(j=-k..k) y[t+j], m=2k+1, followed explicitly by "the k is set 6 and 3". Its literal monthly filter is therefore 13 equal centered weights, not period=6. The user then clarified that the SI formula takes precedence. The PRIMARY run therefore uses a 13-point filter and 12 calendar-month seasonal phases. The initially requested six-month setup and local original wrapper's period=freq interpretation remain as two sensitivity families (6 and 12 seasonal phases). Agreement with reported values does not prove which was implemented by the authors. See si_with_math.txt and si_math.txt.
2. **Date cutoff.** Section 2.1 explicitly dates SST data to August 2020; the PDO series is described as 1854–2020. The exact PDO terminal month is therefore not fully established by this sentence alone. The requested primary dataset ends December 2020. A sensitivity table restricts valid targets as if PDO also ended August 2020 and its final half-window (six primary / three sensitivity) decomposed dates were dropped.
3. **Unreported training choices.** 100 epochs, learning rate 0.001, RMSprop momentum 0.9, shuffled batches and min-max scaling to [-1,1] are inherited from the supplied scripts. They are assumptions, not confirmed publication settings. No test-score-based seed selection, checkpoint selection, or tuning is used.
4. **Matched samples.** Primary neural pathways use training targets at integer months 72..1493 inclusive (1422 samples). Both A/B require all 60 inputs and the target to be finite. Primary origins are December 1984–December 2019 (421), requiring six valid centered target dates to respect SI endpoint dropping. First lead-1 target: January 1985; final lead-6 target: June 2020. Six-point sensitivities use training targets 65..1496 (1432 samples), origins May 1984–March 2020 (431). Training targets differ slightly from independently trimming each model; this enforces equal sample counts within each controlled comparison.
5. **Rolling C.** At each origin, recompute the trailing trend (13 points in the primary run) over the available full prefix, estimate the seasonal pattern from that prefix, and refit component min/max. Feed the final 60 normalized values into the frozen training-period B networks, inverse transform with that origin's scalers, and aggregate recursively predicted components. Updating scales/seasonality can induce distribution shift. C is operationally available at t but is not neural retraining or a filter-only intervention.
6. **Retrospective index.** C is a pseudo-real-time experiment conditional on a frozen retrospective NOAA PDO index, not an audit of historical release lags, SST revisions, or future information in EOF/index construction.
7. **Baseline identity.** AR is BIC-selected AR(p), p=1..60, with an intercept and fixed training-only fit. SI Table S1's embedded math specifies ARIMA(6,0,5). A separate supplementary script evaluates that model; AR is not labeled as ARIMA. SAR component baselines select p=1..12.

## Mathematical causality

The primary literal SI uses T[t]=sum(y[t-6:t+7])/13. All 13 weights are 1/13; the positive-lag weights total 6/13. The corresponding causal filter is sum(y[t-12:t+1])/13. The train seasonal estimate uses calendar month. The implementation is tested against seasonal_decompose(train, period=12, filt=np.ones(13)/13, two_sided=True).

For the six-point sensitivity:

For period=6 and filt=None, statsmodels uses `[0.5,1,1,1,1,1,0.5]/6`. With two_sided=True:

T[t] = y[t-3]/12 + (y[t-2]+y[t-1]+y[t]+y[t+1]+y[t+2])/6 + y[t+3]/12.

The positive-lag weights total 5/12. The last three decomposed history positions can contain observations beyond the forecast origin. Dropping only dataset endpoints does not remove this interior-origin dependence. Residuals contain the same future dependence with opposite sign; it cancels in the identity T+S+R=y, but need not cancel after separately forecasting each component.

Setting two_sided=False alone shifts the same seven coefficients to lags -6..0; it does not create the user's requested six-point equal-weight trailing mean. B therefore implements that mean explicitly. The diagnostic measures actual weights by unit impulses rather than merely printing an assumed list.

## Inference

- Seeds 0..29 are paired by component initialization and mini-batch order; A/B use the same dates.
- Seed bootstrap: 10,000 paired resamples of the 30 per-seed metric differences. Wilcoxon signed-rank and paired t tests are also provided. Holm correction covers 18 lead-by-metric tests separately for each comparison and test family.
- Time uncertainty: 2,000 paired circular moving-block bootstrap resamples of origins; all six leads and all seeds share each resample. Metrics are calculated separately for each seed, then averaged. Primary block length is 24 months, sensitivity 12/60 months. These intervals condition on fitted models and do not include training-climate or data-vintage uncertainty. The 60-month choice is relevant because inputs overlap for 60 months.
- Reported block bootstrap p-values use the centered-bootstrap approximate null distribution, with a finite-resample correction. CI estimates and block-length sensitivity are more informative than treating these as exact tests.
- The delta comparison changes filter phase/response as well as future availability. It diagnoses noncausal preprocessing's role; it cannot uniquely assign all the difference to a single mathematical leakage channel or establish the exact fraction of original published skill.

## Scientific decision rule

No numeric threshold is chosen after seeing results. Report lead-specific effect sizes and both uncertainty types, check agreement with reported skill and baseline advantages, and then describe evidence as large/moderate/small with the qualifications above. H1 (future dependence) is an exact implementation fact independent of any neural result. A strong claim about the *published* magnitude additionally requires close numerical reproduction and resolution of remaining implementation ambiguities.
