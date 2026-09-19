# Conclusion strength before revision

## Decision

现有的主实验支持 **Level 3 — Major effect，限于本控制重建**。结论不是因为“出现正滞后权重”就预先设定，而是由共同日期、30 个配对种子、时间块区间及基线排名共同决定。对**原文已报告数值**的精确归因仍不充分；需要保留“warrants reassessment”的边界。

## Three levels and their applicability

| Level | Evidence that would justify it | Decision using current results |
|---|---|---|
| 1 Minor effect | 差异小、接近训练波动，基线排名基本不变 | 不符合本重建：lead 3 和 6 的 ΔR 分别 .330 与 .538 |
| 2 Material effect | 差异稳定且较大，但 causal SGRU 仍保持多数基线优势 | 本重建的变化比此更强：causal 的主要比较优势消失 |
| 3 Major effect | 分数明显下降且模型优势消失或反转；多种不确定性检查支持 | 符合主实验；不能扩大成“原文全部结果被证伪” |

## Quantitative basis

Lead 1/3/6 的 centered R 为 .912/.895/.848，causal 为 .857/.566/.310。24 月配对时间块 ΔR 的 95% 区间分别为 [.043,.077]、[.246,.458]、[.385,.743]。12/24/60 月块长下所有 lead 的 ΔR 区间均为正。六个月 ΔRMSE=.467，ΔMAE=.375。原始数据出处为 `results/table_B.csv`。

六个月 plain GRU、Persistence、ARIMA(6,0,5) 的 R 分别为 .447、.510、.512。因果 SGRU 的 R=.310，均低于这些基线；centered 为 .848。排序变化是实质影响的证据，不仅是一个小 p 值。来源为 `results/summary.csv` 和 `results/arima_paper_baseline/metrics.csv`。

配对 Wilcoxon 的 Holm 校正 p=3.35×10^-8，覆盖每个比较中的 18 个 lead×metric；这只反映固定测试记录下的训练重复。气候样本的不确定性另用时间块 bootstrap。区间不涵盖未知原作者设置、资料修订或训练气候抽样。

## Recommended wording

> In our controlled reconstruction, the performance advantage is substantially reduced when decomposition is restricted to observations available at each forecast origin. The documented information dependence and the sensitivity of skill warrant reassessment of the reported advantage under a causal evaluation.

这里前一句是 Supported（有配对实验），后一句是 Supported recommendation（结合方法证明）。可以确定写“the documented centered trend uses future observations”；不必把已由公式证明的事实弱化成“may”。谈原作者实际代码及已发表数值的精确归因时，才需使用 conditional / may / requires clarification。

## What remains supported

原文提出的三路建模框架、组件求和和递归预测机制并不因本诊断而失去定义或实现价值。本因果重建仍有正的样本外相关，尤其短 lead；这不足以证明优于强基线，也不意味着所有合理因果滤波或重新调参后的 SGRU 都无效。年尺度结论未作对应实证重估，不在本 Comment 的定量结论范围内。

## What remains unresolved

原作者采用的确切滤波参数和版本、完整训练约定、样本掩码以及原始 PDO 数据版本未被认证。13 点主实验不逐数复现 Table 1，六点敏感性短 lead 更接近也不能替代代码证据。滤波干预同时改变表示与相位，故不报告“原文提升中 x% 来自泄漏”。EWMA 结果用于检验是否局限于一种因果滤波，不能消除所有表示变化的混杂。

## EWMA robustness update

预先按 13 点尺度确定 α=1/7 的 EWMA 已完成 30 个种子。六个月 R=.410，centered−EWMA ΔR=.438，24 月时间块 95% CI=[.310,.611]；六个 lead 在 12/24/60 月块长下的区间下界均为正。六个月 ΔRMSE=.407、ΔMAE=.327。它比 trailing MA 的 .310 更好，但仍低于 centered .848，也未超过这里的 plain GRU .447、Persistence .510 或 ARIMA .512。数据来自 `results_ewma/summary.csv` 和 `significance.csv`。

因此 Level 3 对**控制重建的优势变化**仍成立；不同因果滤波表现不同则进一步要求避免唯一归因。此附加检验加强敏感性结论，不将其升级成原论文全部数值已被定量归因。
