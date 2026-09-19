# GRU comparison for the Comment

Reported GRU values were checked against Qin et al. (2022), Table 1: https://doi.org/10.1029/2021GL096479. Reconstruction scores come from results/summary.csv in the reproducibility package. All reconstruction values are means over 30 seeds on the same 421 forecast origins. Published values are reference benchmarks; their data vintage, exact forecast mask and fitting choices are not established as identical.

| Lead | Qin GRU R | Centered SGRU R | Causal trailing SGRU R | Same-date plain GRU R |
|---:|---:|---:|---:|---:|
| 1 | 0.870 | 0.912 | 0.857 | 0.859 |
| 2 | 0.751 | 0.890 | 0.699 | 0.719 |
| 3 | 0.657 | 0.895 | 0.566 | 0.614 |
| 4 | 0.589 | 0.894 | 0.466 | 0.545 |
| 5 | 0.541 | 0.872 | 0.385 | 0.491 |
| 6 | 0.506 | 0.848 | 0.310 | 0.447 |

## Suggested replacement or addition to the results paragraph

Restricting preprocessing to available observations also changes the comparison with an undecomposed GRU. At six months, mean correlation is 0.848 for the centered reconstruction, 0.310 for causal trailing SGRU, and 0.447 for a plain GRU evaluated on the same forecast origins. Corresponding RMSE values are 0.686, 1.153, and 1.043, and MAE values are 0.555, 0.930, and 0.837. Thus, the centered model's mean-score advantage over this matched GRU baseline does not persist under causal trailing preprocessing. Qin et al.'s Table 1 reports six-month GRU correlation of 0.506, RMSE of 1.008, and MAE of 0.801, also numerically better than our causal trailing reconstruction. Those published scores provide context rather than a matched statistical comparison. These results show sensitivity of model rankings to preprocessing; they do not uniquely quantify the contribution of look-ahead information to the published skill.

## Current figure caption

See [the current two-row figure caption](../figures/README.md).

## Interpretation limits

The causal trailing reconstruction has lower mean R and higher mean RMSE and MAE than the same-date plain GRU at every lead. This is a descriptive comparison, not a new significance test. At lead one, mean R differs by only about 0.002. Do not state that causal SGRU is significantly worse than GRU at all leads without a corresponding paired time-block analysis. No training or uncertainty calculations were rerun for this figure update. The CSV retains full precision and standard deviations.
