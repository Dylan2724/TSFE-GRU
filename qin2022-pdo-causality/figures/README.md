# Current Comment figure

`figure1.png` (450 dpi), `figure1.pdf` (vector) and `figure1_data.csv` are the
current Figure 1. Regenerate with:

```shell
python tools/build_release.py --tables-only
python tools/build_figure.py
```

Figure 1a has only two rows: **Qin et al. SI centered** (offsets -6…+6) and
**Causal trailing** (-12…0), with 13 equal weights of 1/13. The Future shading
covers positive offsets +1…+6. Subplots have upper-left (a)–(d) labels and no
titles. Panels b/c include the plain GRU on matched origins and Qin's reported
GRU as a reference. Previously generated `fig1_*`–`fig6_*` images are archived
exploratory/supplementary outputs, not the current main figure.

`figure1_data.csv` is a tidy export of every plotted marker and interval:
panel a uses `offset,weight,future_information_used`; b/c use
`lead,metric,mean,std,source`; d uses `lead,mean,ci_low,ci_high,source`.
Blank fields mean not applicable. Published reference curves have no assigned
standard deviation. Seed shading is ±1 SD, not a confidence interval.

## Figure caption

**Figure 1. Information availability and forecast-skill sensitivity to time-series preprocessing.**
(a) Observation offsets used by the 13-point centered trend described in Qin
et al.'s Supporting Information and the 13-point causal trailing trend. Each
point has weight 1/13. Shading marks observations after the forecast origin.
(b) Pearson correlation across leads 1–6 for the SI-centered and causal
trailing SGRU reconstructions and an undecomposed GRU evaluated on the same
421 forecast origins. Solid curves and shading show means and ±1 standard
deviation across 30 seeds. Dashed curves show SGRU and GRU scores from Qin
et al.'s Table 1 for reference. (c) Corresponding RMSE for the reconstructed
models and reported GRU. (d) Centered-minus-causal correlation differences
with pointwise 95% paired circular block-bootstrap intervals using 24-month
blocks. These intervals compare the two SGRU reconstructions, not their
differences from GRU. Published and reconstructed scores are not a matched
statistical comparison.
