# Qin et al. (2022): monthly PDO reproducibility and causality audit

Completed seeds: 30. Matched forecast origins: 421 (1984-12 through 2019-12).

All scores refer to individual models averaged across seeds, not an ensemble forecast.

Filter window: 13; seasonal phases: 12. This is the primary literal-SI interpretation (k=6, m=13).

## Correlation and comparison with Table 1

| Lead | Qin reported | Centered mean ± SD | Causal mean ± SD | Rolling mean ± SD | GRU mean ± SD |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.949 | 0.912 ± 0.004 | 0.857 ± 0.007 | 0.857 ± 0.006 | 0.859 ± 0.008 |
| 2 | 0.964 | 0.890 ± 0.008 | 0.699 ± 0.019 | 0.699 ± 0.020 | 0.719 ± 0.022 |
| 3 | 0.944 | 0.895 ± 0.009 | 0.566 ± 0.037 | 0.566 ± 0.037 | 0.614 ± 0.037 |
| 4 | 0.822 | 0.894 ± 0.009 | 0.466 ± 0.054 | 0.469 ± 0.055 | 0.545 ± 0.052 |
| 5 | 0.725 | 0.872 ± 0.011 | 0.385 ± 0.077 | 0.390 ± 0.077 | 0.491 ± 0.075 |
| 6 | 0.645 | 0.848 ± 0.016 | 0.310 ± 0.104 | 0.319 ± 0.102 | 0.447 ± 0.097 |

## Centered minus causal skill

Positive ΔR = R(centered) − R(causal); positive error differences = error(causal) − error(centered).
Intervals below resample shared 24-month blocks of forecast origins. Seed p-values are conditional on this test record.

| Lead | ΔR [95% time-block CI] | ΔRMSE | ΔMAE | Seed Wilcoxon Holm p |
|---:|---:|---:|---:|---:|
| 1 | 0.055 [0.043, 0.077] | 0.117 | 0.099 | 3.35e-08 |
| 2 | 0.191 [0.146, 0.266] | 0.291 | 0.240 | 3.35e-08 |
| 3 | 0.330 [0.246, 0.458] | 0.425 | 0.344 | 3.35e-08 |
| 4 | 0.428 [0.312, 0.604] | 0.485 | 0.390 | 3.35e-08 |
| 5 | 0.487 [0.354, 0.682] | 0.483 | 0.393 | 3.35e-08 |
| 6 | 0.538 [0.385, 0.743] | 0.467 | 0.375 | 3.35e-08 |

## Scope of interpretation

The future-dependence of the centered trend is established exactly by impulse response and perturbation tests. Performance differences measure sensitivity to a change in preprocessing, including filter phase and frequency response; they do not identify an exact causal fraction of the published skill.

SI embedded mathematics states m=2k+1 and monthly k=6, implying 13 centered points. Following the user’s clarification, the primary interpretation is 13 centered points and 12 calendar-month seasonal phases. Six-point experiments are retained as implementation sensitivities because the supplied original wrapper uses period=freq. Agreement of one interpretation with Table 1 is evidence of compatibility, not proof of the authors’ exact code.

Learning rate 0.001, 100 epochs, RMSprop momentum 0.9 and min-max scaling follow the supplied local scripts, not an independently verified author release. The current NOAA index differs slightly from the supplied local snapshot. The paper dates its SST data through August 2020; the exact PDO terminal month is ambiguous. The primary requested PDO data block ends December 2020. paper_cutoff_sensitivity.csv restricts the evaluation accordingly without refitting.

A/B use decomposition within separate train/test blocks and shared valid dates. The 60-month test-only input and endpoint trimming mean the first scored target is 1985-01-01, even though the test block begins January 1979. The last six-month target is 2020-06-01. No claim is made that every 1979–2020 month was scored.

Experiment C refits preprocessing at each origin, then uses the frozen pre-1979 causal GRU. It is an expanding preprocessing experiment, not monthly neural-network retraining. C also changes the normalizer and seasonal estimate, so A/B is the more direct filter comparison.

Baseline AR uses BIC-selected AR(p), p=1..60, and is not the SI ARIMA(6,0,5) implementation. SAR baselines use separate component AR models to test whether the centered advantage also occurs without a neural network.

The NOAA input is a retrospectively produced index. C is causal conditional on this index record; it cannot establish genuine historical data-vintage availability or remove look-ahead in upstream EOF/index construction.

See README.md and audit/method_audit.md for provenance, reproducibility commands and unresolved choices.
