# Qin et al. (2022): monthly PDO reproducibility and causality audit

Completed seeds: 30. Matched forecast origins: 431 (1984-05 through 2020-03).

All scores refer to individual models averaged across seeds, not an ensemble forecast.

Filter window: 6; seasonal phases: 12. This is a six-point implementation sensitivity, not the literal SI equation.

## Correlation and comparison with Table 1

| Lead | Qin reported | Centered mean ± SD | Causal mean ± SD | Rolling mean ± SD | GRU mean ± SD |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.949 | 0.947 ± 0.002 | 0.861 ± 0.004 | 0.861 ± 0.004 | 0.860 ± 0.008 |
| 2 | 0.964 | 0.958 ± 0.004 | 0.717 ± 0.011 | 0.718 ± 0.011 | 0.717 ± 0.024 |
| 3 | 0.944 | 0.948 ± 0.010 | 0.610 ± 0.019 | 0.610 ± 0.019 | 0.614 ± 0.037 |
| 4 | 0.822 | 0.826 ± 0.018 | 0.539 ± 0.031 | 0.539 ± 0.032 | 0.548 ± 0.042 |
| 5 | 0.725 | 0.702 ± 0.037 | 0.480 ± 0.051 | 0.480 ± 0.052 | 0.498 ± 0.046 |
| 6 | 0.645 | 0.570 ± 0.103 | 0.416 ± 0.082 | 0.416 ± 0.083 | 0.458 ± 0.048 |

## Centered minus causal skill

Positive ΔR = R(centered) − R(causal); positive error differences = error(causal) − error(centered).
Intervals below resample shared 24-month blocks of forecast origins. Seed p-values are conditional on this test record.

| Lead | ΔR [95% time-block CI] | ΔRMSE | ΔMAE | Seed Wilcoxon Holm p |
|---:|---:|---:|---:|---:|
| 1 | 0.086 [0.070, 0.116] | 0.205 | 0.167 | 3.35e-08 |
| 2 | 0.241 [0.193, 0.327] | 0.443 | 0.362 | 3.35e-08 |
| 3 | 0.339 [0.263, 0.464] | 0.487 | 0.384 | 3.35e-08 |
| 4 | 0.287 [0.207, 0.407] | 0.284 | 0.223 | 3.35e-08 |
| 5 | 0.222 [0.139, 0.328] | 0.155 | 0.120 | 3.35e-08 |
| 6 | 0.154 [0.066, 0.258] | 0.071 | 0.054 | 2.08e-05 |

## Scope of interpretation

The future-dependence of the centered trend is established exactly by impulse response and perturbation tests. Performance differences measure sensitivity to a change in preprocessing, including filter phase and frequency response; they do not identify an exact causal fraction of the published skill.

SI embedded mathematics states m=2k+1 and monthly k=6, implying 13 centered points. Following the user’s clarification, the primary interpretation is 13 centered points and 12 calendar-month seasonal phases. Six-point experiments are retained as implementation sensitivities because the supplied original wrapper uses period=freq. Agreement of one interpretation with Table 1 is evidence of compatibility, not proof of the authors’ exact code.

Learning rate 0.001, 100 epochs, RMSprop momentum 0.9 and min-max scaling follow the supplied local scripts, not an independently verified author release. The current NOAA index differs slightly from the supplied local snapshot. The paper dates its SST data through August 2020; the exact PDO terminal month is ambiguous. The primary requested PDO data block ends December 2020. paper_cutoff_sensitivity.csv restricts the evaluation accordingly without refitting.

A/B use decomposition within separate train/test blocks and shared valid dates. The 60-month test-only input and endpoint trimming mean the first scored target is 1984-06-01, even though the test block begins January 1979. The last six-month target is 2020-09-01. No claim is made that every 1979–2020 month was scored.

Experiment C refits preprocessing at each origin, then uses the frozen pre-1979 causal GRU. It is an expanding preprocessing experiment, not monthly neural-network retraining. C also changes the normalizer and seasonal estimate, so A/B is the more direct filter comparison.

Baseline AR uses BIC-selected AR(p), p=1..60, and is not the SI ARIMA(6,0,5) implementation. SAR baselines use separate component AR models to test whether the centered advantage also occurs without a neural network.

The NOAA input is a retrospectively produced index. C is causal conditional on this index record; it cannot establish genuine historical data-vintage availability or remove look-ahead in upstream EOF/index construction.

See README.md and audit/method_audit.md for provenance, reproducibility commands and unresolved choices.
