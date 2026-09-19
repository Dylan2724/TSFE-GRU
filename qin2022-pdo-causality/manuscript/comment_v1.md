# Comment on “Deep Learning for Multi-Timescales Pacific Decadal Oscillation Forecasting” by Qin et al. (2022): Causality in Time-Series Decomposition

## Key Points

- The documented centered trend uses future test observations despite splitting training and testing before decomposition.
- In controlled reconstructions, restricting preprocessing to available observations substantially reduces forecast skill.
- The implemented filter requires clarification, and the reported advantage warrants evaluation at each forecast origin.

## Abstract

Qin et al. (2022) reported high skill in forecasting the Pacific decadal oscillation using a seasonal gated recurrent unit model. We examine the temporal causality of its decomposition step. The centered moving average specified in their supporting information uses future observations within the testing period, despite prior separation of training and testing data. In controlled reconstructions over 30 paired random seeds, replacing this filter with a causal trailing average reduces six-month correlation from 0.848 to 0.310; the difference is 0.538, with a 95% time-block bootstrap interval of 0.385–0.743. A second causal filter, exponential smoothing, yields 0.410. These reconstructions do not exactly reproduce the published scores and cannot uniquely attribute their source. Nevertheless, the documented information dependence and substantial sensitivity warrant reassessing the reported forecasting advantage with all preprocessing restricted to observations available at each forecast origin.

## Plain Language Summary

A climate forecast can use only information available when it is issued. A published method separates the Pacific decadal oscillation record into smooth and fluctuating components before predicting them. Its documented smoothing rule uses observations on both sides of each month, including months that the model is supposed to predict. Separating training years from testing years does not remove this dependence within the testing period. Our repeated experiments show substantially lower performance with two smoothing rules that use only available observations. Differences from the published implementation prevent an exact attribution of its reported scores. The results nevertheless show why the timing of preprocessing matters when assessing whether a climate prediction method can work as observations arrive.

## Main Text

### 1. Published procedure and information availability

Qin et al. (2022) introduced a seasonal gated recurrent unit (SGRU) framework that forecasts the Pacific decadal oscillation (PDO) through separate trend-cycle, seasonal, and residual pathways. The approach offers a way to combine time-series decomposition with nonlinear sequence modeling, and its monthly correlations reach 0.949, 0.964, and 0.944 at leads of one to three months (their Table 1). We focus on one methodological aspect of this evaluation: whether the decomposition respects the information available when a forecast is issued. The supporting information specifies a centered trend that uses observations after the nominal forecast origin. This dependence raises a concern about interpreting the reported advantage as prospective forecasting skill, even when the neural-network weights are fitted only to earlier years.

Qin et al. explicitly separate the 1854–1978 training period from the 1979–2020 testing period before decomposition (§2.2.3). Their supporting information describes the additive identity, with a moving-average trend-cycle and a training-derived seasonal template reused in testing:

\[
y_s=T_s+S_s+R_s,\qquad T_s=\frac{1}{m}\sum_{j=-k}^{k}y_{s+j},\quad m=2k+1. \tag{1}
\]

The monthly setting is \(k=6\), hence 13 equally weighted observations from \(s-6\) through \(s+6\), rather than a six-observation window. We follow this formula in the primary reconstruction. The cited `seasonal_decompose` function defaults to `two_sided=True`, consistent with classical centered decomposition (Hyndman & Athanasopoulos, 2018; statsmodels developers, n.d.). The default establishes filter direction; its width also depends on the supplied period or filter. Thus, the documented equation provides stronger evidence for the stated information dependence than the library name alone.

Let \(\mathcal{F}_t=\sigma(y_\tau:\tau\leq t)\) represent observations available at forecast origin \(t\). A prospective input must be constructible from this information. Equation 1 instead gives \(T_t\) a nonzero dependence on each of \(y_{t+1},\ldots,y_{t+6}\) (Figure 1a). Under unrestricted future observations, it cannot be computed from \(\mathcal{F}_t\) alone. Splitting before decomposition prevents direct mixing across the training boundary, but leaves this look-ahead dependence within the testing period. A training-derived seasonal template does not remove it. Dropping the endpoints of the complete testing block likewise differs from enforcing information availability at every interior forecast origin.

The dependence can be demonstrated without fitting a network. Subtracting adjacent centered trends yields \(13(T_s-T_{s-1})=y_{s+6}-y_{s-7}\), and therefore

\[
y_{t+L}=13\bigl(T_{t+L-6}-T_{t+L-7}\bigr)+y_{t+L-13},\qquad L=1,\ldots,6. \tag{2}
\]

Every quantity on the right has a time label within the 60-month input history ending at \(t\); the past raw index is recoverable from the three supplied components. The combined representation therefore contains enough information to recover the future targets exactly. This identity is an information diagnostic, not an admissible forecasting method, and it does not show that independently trained GRUs learn the identity. It also explains why labeling a component as historical does not establish its availability. Although future-dependent terms cancel when observed components are summed, the same cancellation need not occur after separate nonlinear predictions.

The recursive forecast equations are not the primary concern. Qin et al. (§2.3, Equations 7–8) describe feeding earlier predictions into subsequent steps. That recursion is causal when its initial history is available at issuance, and our implementation follows it without inserting future observations. However, recursive prediction cannot correct information already embedded in its initial decomposed inputs. This distinction isolates the evaluation question from the choice of recurrent architecture.

### 2. Controlled reconstruction

We compared the documented centered trend (A) with a causal trailing trend (B), using one frozen NOAA PDO record for January 1854–December 2020 and the published training/testing division (NOAA NCEI, 2026). The replacement is

\[
T_s^{\mathrm{causal}}=\frac{1}{13}\sum_{j=0}^{12}y_{s-j}. \tag{3}
\]

Each experiment estimates a zero-mean, 12-calendar-month seasonal template from its detrended training data and fixes it during testing; residuals complete the additive identity. Scaling uses training data only. Each of three pathways has one GRU layer with 10 hidden units, a 60-month history, and a one-step output, trained with batch size 32, absolute-error loss, and RMSprop. Six-month forecasts recursively feed predicted components into their respective pathways. We use 30 paired seeds with shared initial weights and batch orders; training choices not specified in the paper are fixed and disclosed in Supporting Information S1.

All primary comparisons use the same 1,422 training samples and 421 monthly forecast origins, December 1984–December 2019, after enforcing common valid histories and endpoints. The designated 1979–2020 testing block therefore does not imply that every month is scored. We calculate each trained model's correlation, root-mean-square error (RMSE), and mean absolute error (MAE), then average scores across seeds. These are not scores of an ensemble-mean prediction. To distinguish training randomness from test-record uncertainty, we report seed variability separately from paired circular block-bootstrap intervals using 2,000 resamples of 24-month blocks. The same resampled origins are used across methods, seeds, and leads; Supporting Information S1 includes 12- and 60-month block sensitivities and paired seed tests.

Centered preprocessing produces substantially higher skill in this reconstruction (Figure 1b–d). At leads one, three, and six, mean correlations change from 0.912, 0.895, and 0.848 to 0.857, 0.566, and 0.310 under causal preprocessing. The corresponding centered-minus-causal differences are 0.055, 0.330, and 0.538, with 95% block-bootstrap intervals of [0.043, 0.077], [0.246, 0.458], and [0.385, 0.743]. All six correlation-difference intervals remain positive across the tested block lengths. At six months, causal preprocessing increases RMSE by 0.467 and MAE by 0.375 PDO-index units. The intervals are pointwise and conditional on the observed record and fitted models; they do not incorporate uncertainty in the original implementation or data vintage.

To test whether the result is specific to a trailing rectangular filter, we repeated the 30-seed comparison with the causal exponential smoother

\[
T_s^{\mathrm{EWMA}}=\alpha y_s+(1-\alpha)T_{s-1}^{\mathrm{EWMA}},\qquad\alpha=1/7. \tag{4}
\]

This value is determined by the 13-point comparison, not selected for test performance: its steady-state weights have mean age six months and white-noise variance gain 1/13, matching the trailing average. It does not match the full frequency response. Training samples, scored dates, architecture, and paired randomization remain unchanged. Six-month correlation is 0.410, higher than for the trailing average but still below centered preprocessing. Future-perturbation checks confirm that both causal constructions leave earlier inputs unchanged. Thus, the sensitivity persists for a second causal filter, while its magnitude depends on the representation used.

An expanding-preprocessing experiment estimates causal components, seasonality, and scaling from observations available through each origin while retaining network weights fitted before 1979. Its six-month correlation is 0.319. On the same origins, plain GRU, persistence, and ARIMA(6,0,5) achieve 0.447, 0.510, and 0.512, respectively. The centered SGRU advantage over these baselines does not survive either causal-filter reconstruction at six months. Component-wise autoregressions also benefit from centered preprocessing, showing that sensitivity is not confined to GRUs. As a further check, we retain centered-trained networks and carry the last available centered trend forward through the final six input months, recomputing residuals. Six-month correlation falls to 0.309. This endpoint intervention avoids retraining but introduces an input-distribution change, so it is corroborating evidence rather than an isolated estimate of the effect of future information.

### 3. Implications and limits

The reconstruction does not numerically reproduce the published scores at all leads. Using `period=6` instead gives a seven-coefficient centered filter with weights \((1,2,2,2,2,2,1)/12\). On the same 421 origins, that sensitivity experiment yields correlations of 0.948, 0.961, and 0.949 at leads one to three, closer to Table 1, but 0.572 at six months. Agreement at selected leads does not authenticate the authors' implementation. This alternative also uses future observations, although over a shorter interval. The distinction between the supporting formula's \(k=6\) and a library argument `period=6`, together with the implemented seasonal period and endpoint treatment, requires clarification.

Several limits constrain attribution. The NOAA snapshot is retrospective, rather than a verified publication-era data vintage, and some training settings are reconstruction assumptions. Replacing the filter changes component definitions, fitted preprocessing parameters, and the learning problem as well as information availability. In particular, the two 13-point averages have identical magnitude responses but differ by a six-month phase shift. A causal model may require different tuning to perform optimally, which this controlled comparison does not establish. EWMA and the endpoint intervention strengthen the sensitivity evidence but do not identify a unique fraction of the published advantage attributable to look-ahead information.

The expanding experiment also does not retrain networks monthly or reconstruct historical releases of the PDO index. It tests preprocessing causality conditional on a fixed retrospective index. Moreover, the uncertainty analysis samples seeds and blocks from one observed test interval; it does not supply independent realizations of multidecadal climate variability. These qualifications matter when generalizing the numerical differences beyond this record. Our quantitative conclusions concern monthly forecasts and should not be extended to the annual experiment without corresponding tests.

The documented centered formula nevertheless has an unambiguous information dependence when used to construct testing histories at their nominal origins. Our controlled reconstructions show that enforcing origin-time availability can substantially alter both skill and rankings against simple baselines. This finding does not rule out useful PDO prediction by GRUs or causal decomposition models. It warrants clarification of the implemented preprocessing and reassessment of the reported advantage before attributing the full improvement to the SGRU architecture. An evaluation that constructs every input using only observations available at each forecast origin would directly address this concern.

## Open Research

The source PDO record is available from NOAA NCEI (2026). The accompanying reproducibility package contains the frozen snapshot and checksums, decomposition diagnostics, configurations, checkpoints, predictions for all seeds, and scripts generating the statistics and figure. **Draft completion item:** deposit the package in a persistent public repository and replace this sentence with its dataset/software citation before submission. No public deposit is claimed here.

## Figure Caption

**Figure 1. Information availability and sensitivity of reconstructed monthly forecast skill.** (a) Observation offsets entering centered and trailing 13-point trends; positive offsets require future observations. (b) Correlation and (c) RMSE over 421 common origins; colored lines show mean scores across 30 seeds and shading shows one standard deviation. The dashed line in (b) shows Qin et al.'s Table 1 for reference; identical implementation and scored dates are not established. (d) Centered-minus-causal correlation differences with pointwise 95% paired 24-month block-bootstrap intervals. Full MAE results, expanding preprocessing, EWMA, and additional controls appear in Supporting Information S1.

## References

Hyndman, R. J., & Athanasopoulos, G. (2018). *Forecasting: Principles and Practice* (2nd ed.). OTexts. [Classical decomposition](https://otexts.com/fpp2/classical-decomposition.html).

NOAA National Centers for Environmental Information (NCEI). (2026). *ERSST version 5 Pacific Decadal Oscillation monthly index* [Data set; snapshot retrieved September 18, 2026; analysis restricted to 1854–2020]. [NOAA index file](https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat).

Qin, M., Du, Z., Hu, L., Cao, W., Fu, Z., Qin, L., Wu, S., & Zhang, F. (2022). Deep learning for multi-timescales Pacific decadal oscillation forecasting. *Geophysical Research Letters, 49*, e2021GL096479. [https://doi.org/10.1029/2021GL096479](https://doi.org/10.1029/2021GL096479).

statsmodels developers. (n.d.). *statsmodels.tsa.seasonal.seasonal_decompose* [Software documentation; implementation audited in version 0.14.2]. [API documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html); [version 0.14.2 source](https://github.com/statsmodels/statsmodels/blob/v0.14.2/statsmodels/tsa/seasonal.py).
