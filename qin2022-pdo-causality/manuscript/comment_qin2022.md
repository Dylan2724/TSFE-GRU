# Comment on “Deep Learning for Multi-Timescales Pacific Decadal Oscillation Forecasting” by Qin et al.

## Key Points

- The documented centered decomposition uses observations unavailable at the forecast origin, even when training and testing are split first.
- Controlled reconstructions show substantially lower forecast skill when preprocessing uses only observations available at issuance.
- Clarifying the implemented filter and evaluating forecasts with origin-available inputs are necessary to establish operational skill.

## Abstract

Qin et al. (2022) reported high skill in forecasting the Pacific decadal oscillation using a seasonal gated recurrent unit model. We examine the information available to its decomposition step. The centered moving average specified in their supporting information uses future observations within the testing period. Under the stated monthly formula, nominally historical components even permit exact algebraic recovery of the next six observations. In independent reconstructions over 30 random seeds, replacing centered preprocessing with a causal trailing average reduces six-month correlation from 0.848 to 0.310; the paired difference is 0.538, with a 95% time-block bootstrap interval of 0.385–0.743. These reconstructions do not exactly reproduce the published scores and cannot uniquely apportion their source. Nevertheless, the documented information dependence and substantial sensitivity warrant re-evaluating the reported forecasting advantage using inputs available at each forecast origin.

## Plain Language Summary

A climate forecast can use only information available when it is issued. A published method first separates the Pacific decadal oscillation record into smooth and fluctuating components. Its documented smoothing rule uses observations on both sides of each month, including months that the model is supposed to predict. Separating training years from testing years does not remove this problem within the testing period. Our repeated experiments show that forecast performance falls substantially when the smoothing step is restricted to available observations. Differences between our reconstruction and the published results prevent an exact attribution of the original scores. We therefore identify the information problem, quantify its effect in controlled experiments, and propose an evaluation that respects the timing of observations.

## Main Text

Qin et al. (2022) proposed a seasonal gated recurrent unit (SGRU) model that decomposes the Pacific decadal oscillation (PDO) index into trend-cycle, seasonal, and residual components, forecasts each component, and sums their predictions. Their monthly results include correlations of 0.949, 0.964, and 0.944 at leads of one to three months. These findings motivate scrutiny of what information enters a forecast. Here we address the monthly experiment: the documented decomposition constructs some nominally historical inputs using observations after the forecast origin. This issue affects the interpretation of forecast skill independently of whether the neural-network weights were fitted only on the training period.

The paper separates 1854–1978 training data from 1979–2020 testing data before decomposition. Its supporting information specifies an additive decomposition, a moving-average trend, and a seasonal template estimated from training data and reused for testing. Reusing that template respects the train–test boundary. However, the trend formula is

\[
T_s=\frac{1}{m}\sum_{j=-k}^{k}y_{s+j},\qquad m=2k+1. \tag{1}
\]

The supporting text sets monthly \(k=6\), implying **13 equally weighted observations**, from \(s-6\) through \(s+6\). We follow this formula in the primary reconstruction. At a forecast origin \(t\), \(T_t\) therefore contains the observations for all six forecast months. This is consistent with classical centered decomposition (Hyndman & Athanasopoulos, 2018). The cited `statsmodels.seasonal_decompose` implementation also defaults to `two_sided=True` (statsmodels developers, n.d.). The library default establishes filter direction; the supplied period or filter determines its width.

The information dependence can be established without training a model. Subtracting adjacent trends in Equation 1 gives

\[
13(T_s-T_{s-1})=y_{s+6}-y_{s-7}.
\]

For \(L=1,\ldots,6\), setting \(s=t+L-6\) yields

\[
\boxed{y_{t+L}=13\bigl(T_{t+L-6}-T_{t+L-7}\bigr)+y_{t+L-13}.} \tag{2}
\]

Every quantity on the right has a time label no later than \(t\), and all lie within the specified 60-month input history. The past raw index is recoverable from the supplied components because \(y=T+S+R\). Thus, the combined input representation contains enough information to recover the six future targets exactly. Equation 2 is a leakage diagnostic, not an admissible forecasting method, and does not imply that three independently trained pathways learn this identity. Numerical checks reproduce the targets to floating-point precision. The decisive distinction is between a feature’s time label and when the observations needed to construct it become available.

Splitting the record before decomposition prevents direct mixing across the training boundary but leaves this dependence at interior testing origins. Removing the endpoints of the complete testing record likewise does not enforce availability at each origin. Although future-dependent terms cancel when the observed components are added back together, they need not cancel after separate nonlinear forecasts. Consequently, decomposition of the completed testing record evaluates a different information setting from forecasting as observations arrive.

We quantified this sensitivity using a frozen NOAA monthly PDO record spanning January 1854–December 2020 (NOAA NCEI, 2026). Experiment A applies Equation 1 separately to training and testing blocks. Experiment B replaces it with the strictly causal trend

\[
T_s^{\mathrm{causal}}=\frac{1}{13}\sum_{j=0}^{12}y_{s-j}. \tag{3}
\]

For each experiment, a zero-mean, 12-calendar-month seasonal template is estimated only from detrended training observations and fixed for testing; residuals complete the additive identity. Component scaling uses training data only. Each pathway has one GRU layer with 10 hidden units, a 60-month history, and one-step output. Training uses batch size 32, absolute-error loss, and RMSprop. Six-step forecasts recursively feed predicted components back into their respective pathways without inserting future observations. Across 30 paired seeds, A and B share initialization and batch order. Unreported implementation choices are fixed and disclosed in Supporting Information S1.

All primary comparisons use the same 421 monthly origins, December 1984–December 2019, after enforcing common valid histories and endpoints. Thus, 1979–2020 denotes the testing block, not the dates of every scored target. Scores are calculated for individual trained models and then averaged; they are not ensemble-prediction scores. To distinguish training randomness from uncertainty associated with the test record, we report seed variability and paired circular moving-block bootstrap intervals, using 2,000 resamples of 24-month blocks shared across methods. Supporting Information S1 also reports paired seed tests and sensitivity to 12- and 60-month blocks.

The centered reconstruction substantially outperforms the causal reconstruction (Figure 1). At leads one, three, and six, mean correlations change from 0.912, 0.895, and 0.848 to 0.857, 0.566, and 0.310. The corresponding centered-minus-causal differences are 0.055, 0.330, and 0.538, with 95% block-bootstrap intervals of [0.043, 0.077], [0.246, 0.458], and [0.385, 0.743]. All six correlation-difference intervals remain positive across the tested block lengths. At six months, causal preprocessing increases root-mean-square error by 0.467 and mean absolute error by 0.375 PDO-index units. These estimates demonstrate substantial sensitivity in the controlled reconstruction; they are not estimates of a uniquely identifiable fraction of the published skill.

Further checks support this interpretation. An expanding experiment recomputes causal components, the seasonal template, and normalization from observations available through each origin, while retaining network weights fitted before 1979. Its six-month correlation is 0.319, close to Experiment B. This is an expanding-preprocessing experiment, not monthly network retraining. On the same origins, plain GRU, persistence, and ARIMA(6,0,5) attain six-month correlations of 0.447, 0.510, and 0.512, respectively. The centered SGRU advantage over these baselines therefore does not survive in our causal reconstruction. Component-wise autoregressions also benefit from centered preprocessing, indicating that the effect is not specific to GRUs.

We additionally retain the centered-trained networks and modify only unavailable endpoint inputs at each origin. Following an endpoint option mentioned in the original supporting information, the last available centered trend is carried forward through the final six input months, and residuals are recomputed. Six-month correlation falls from 0.848 to 0.309. This intervention avoids retraining, but changes the input distribution; it is corroborating evidence rather than an isolated estimate of the effect of future information.

The reconstruction has consequential limits. First, Equation 1 does not reproduce the published lead-dependent correlations numerically. A sensitivity experiment using `period=6` instead produces a seven-coefficient centered filter, with weights \((1,2,2,2,2,2,1)/12\). On the same 421 origins, its correlations at leads one to three are 0.948, 0.961, and 0.949, closer to Table 1, whereas its six-month correlation is 0.572. Numerical agreement does not authenticate the authors’ implementation. This alternative remains noncausal and algebraically encodes the next three observations, as shown in Supporting Information S1. The distinction between the documented \(k=6\) formula and a library argument `period=6` therefore requires clarification.

Second, the NOAA snapshot is retrospective and is not a verified publication-era data vintage; some training choices are reconstruction assumptions rather than independently verified author settings. Third, replacing the centered filter changes its phase response and the resulting component-learning problem as well as information availability. The 13-point filters have equal magnitude responses but different timing. These differences prevent attributing the entire performance change exclusively to one mechanism. Expanding preprocessing also cannot establish historical availability of the retrospectively constructed PDO index. Our numerical findings concern monthly forecasts and should not be extended quantitatively to the annual experiment.

Nevertheless, the documented centered formula has an unambiguous information defect when used to construct testing histories at their nominal forecast origins. Our reconstructions show that respecting origin-time availability can materially alter both estimated skill and rankings against simple baselines. We therefore recommend clarification of the implemented filter, seasonal period, endpoint treatment, and data vintage, followed by evaluation with preprocessing restricted to observations available at each forecast origin. Until such an evaluation is available, the reported advantage should not be interpreted as established operational forecasting skill. This concern is about the evidence for the reported advantage, rather than the potential of neural networks to forecast the PDO.

## Open Research

The source PDO index is available from NOAA NCEI (2026). The accompanying reproducibility package contains the frozen input snapshot and checksums, decomposition diagnostics, training configurations, checkpoints, predictions for all 30 seeds, and scripts generating the statistics and figure. **Draft completion item:** deposit this package in a persistent public repository and replace this sentence with its dataset/software citation and identifier before submission; no public deposit is claimed here.

## Figure Caption

**Figure 1. Information availability and sensitivity of reconstructed monthly forecast skill.** (a) Observation offsets entering the centered and trailing 13-point trends; positive offsets are future observations. (b) Mean correlation over 30 seeds on 421 common origins. Shading denotes one standard deviation across seeds. Qin et al.’s Table 1 values are shown for reference; equivalence of their scored dates and implementation is not established. (c) Centered-minus-causal correlation differences with pointwise 95% paired 24-month block-bootstrap intervals. Expanding preprocessing retains pre-1979 network weights. Full metrics and sensitivity experiments are in Supporting Information S1.

## References

Hyndman, R. J., & Athanasopoulos, G. (2018). *Forecasting: Principles and Practice* (2nd ed.). OTexts. [Classical decomposition](https://otexts.com/fpp2/classical-decomposition.html).

NOAA National Centers for Environmental Information (NCEI). (2026). *ERSST version 5 Pacific Decadal Oscillation monthly index* [Data set; snapshot retrieved September 18, 2026; analysis restricted to 1854–2020]. [NOAA index file](https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat).

Qin, M., Du, Z., Hu, L., Cao, W., Fu, Z., Qin, L., Wu, S., & Zhang, F. (2022). Deep learning for multi-timescales Pacific decadal oscillation forecasting. *Geophysical Research Letters, 49*, e2021GL096479. [https://doi.org/10.1029/2021GL096479](https://doi.org/10.1029/2021GL096479).

statsmodels developers. (n.d.). *statsmodels.tsa.seasonal.seasonal_decompose* [Software documentation; implementation audited in version 0.14.2]. [API documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html); [version 0.14.2 source](https://github.com/statsmodels/statsmodels/blob/v0.14.2/statsmodels/tsa/seasonal.py).
