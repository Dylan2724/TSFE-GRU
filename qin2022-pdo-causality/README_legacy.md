# Qin 2022 PDO causality and reproducibility

本目录汇集 Qin et al. (2022) 月尺度 PDO 预测的独立重建、因果预处理对照及 Comment 材料。主实验按 SI 公式采用 **k=6、13 点窗口**；含 30 seeds、EWMA 和六点解释敏感性结果。

## 从这里开始

- `data/`：冻结 NOAA 原始快照、1854–2020 月 PDO CSV、数据来源和 SHA-256。
- `src/`、`experiments/`、`tests/`：分解、训练、诊断与统计代码。
- `results/`：13 点主实验的权重、预测、统计和基线。
- `results_ewma/`：新增 30-seed 因果 EWMA 对照。
- `results_window6/`、`results_season12/`：两种六点解释敏感性。
- `manuscript/README_v1.md`：Comment、证据矩阵、审稿自检和图件索引。
- `audit/`：数值和信息依赖诊断；不附原论文全文摘录或扫描图。

直接读取 CSV、NPZ 预测和图件无需重新训练。以下工具仅使用 Python 标准库：

```shell
python tools/verify_snapshot.py
python tools/restore_batch_orders.py
```

第二条将 `compute/permutations.npz` 无损恢复为训练脚本使用的 `.npy`，并核对原始 SHA-256。恢复后的大数组已加入 `.gitignore`；公开版本保留压缩存档。其他 `.npz` 预测无需解压。精确批次恢复应在重跑 GPU 流程或 `manuscript/build_v1_assets.py` 前完成。

主实验可独立运行；Word 稿件构建还需要 python-docx、lxml 与 Microsoft Office 的 MML2OMML 样式表，它不是训练依赖。原文通过 DOI 引用，来源见 `DATA_SOURCES.md`。

以下保留完整实验说明。

---

# Qin 2022 PDO 可复现性与因果预测检验

独立实验目录，不修改原有脚本、数据或模型。目标是检查 `seasonal_decompose` 的未来信息依赖，并比较 30 个配对随机种子下的预测性能。

## 运行

交付的完整 30 种子结果使用 GPU 上独立 GRU 的分块对角批量计算，关闭 TF32，启用确定性算法。每条通路仍是独立的单层 10 单元网络；跨网络的连接始终为零，跨网络梯度在更新前屏蔽，损失是各网络批内平均 L1 的和。`audit/grouped_equivalence.json` 记录与逐网络 CUDA 计算的等价性检验。已完成的 CPU 对照子集单独保留在 `audit/cpu_reference/`，不混入正式统计。

以下是更容易在普通环境运行的逐网络 CPU 参考流程；为避免覆盖交付结果，请用一个新目录，或以 `--results` 指定重算结果。不同 PyTorch/硬件后端不保证最终训练轨迹逐比特一致。

在此目录运行（也可给脚本绝对路径）：

```powershell
python -m pip install -r requirements.txt
python src/download_pdo.py
python -m unittest discover -s tests -v
python src/leakage_diagnostic.py --date 2000-01
python experiments/run_literal_si.py --seeds 30 --workers 4 --output results_cpu_reproduction
python experiments/compare_centered_causal.py --results results_cpu_reproduction
```

随机种子 0–29；每个神经网络 100 epochs。每组实验训练 30×(3+3+1)=210 个网络；C 使用 B 的训练期权重，每个起点更新预处理。保存每个网络的权重、每 epoch 训练损失及所有逐起点逐 lead 预测。CPU 参考流程可以按已完成种子续跑。`--workers` 可按机器资源调整。依赖锁定见 requirements.txt / results/environment.json。

精确对应交付结果的批量 GPU 流程见 [GPU 复现说明](audit/GPU_REPRODUCTION.md)。初始参数、每个种子的完整批次顺序、最终独立网络权重都已保存，可直接重建预测而无需重新训练。

已有预测时，只重建统计表和图：

```powershell
python experiments/compare_centered_causal.py
python experiments/operational_full_period.py
python experiments/fixed_model_intervention.py
python experiments/arima_paper_baseline.py
python experiments/compare_interpretations.py
```

**重要原文核对及用户澄清：** SI 嵌入公式明确写 `m=2k+1`，月尺度 `k=6`，按字面是 **13 点**，而非 6 点窗口。用户确认“按照补充材料公式为准”，因此主实验使用 **13 点滤波 + 12 日历月份季节项**；因果对照保持相同窗口宽度 13。以下两组保留初始任务及本地脚本的六点解释，作为敏感性实验，不能混入主结果：

```powershell
python experiments/run_30_seeds.py --output results_window6_cpu_reproduction --seeds 30 --workers 6
python experiments/run_30_seeds.py --seasonal-period 12 --output results_season12_cpu_reproduction --seeds 30 --workers 6
```

短流程验证（不能替代正式结果）：

```powershell
python experiments/run_30_seeds.py --seeds 1 --epochs 2 --workers 1 --output results_smoke
```

## 核心设置

| 项目 | 设置 |
|---|---|
| 输入数据 | NOAA ERSST v5 PDO，1854-01 至 2020-12，冻结下载及 SHA256 |
| 训练/测试数据块 | 1854–1978 / 1979–2020，分解前按日期切分 |
| A | additive，13 个等权居中观测 t−6..t+6，two_sided=True，端点不外推 |
| B | 13 个等权尾随观测 t−12..t，季节项仅从训练期估计并固定 |
| C | 每个起点只访问原始数据前缀，重估尾随趋势、季节项、min/max；固定 B 网络 |
| 模型 | T/S/R 独立单层 GRU，各 10 units，线性一步输出 |
| 训练 | 输入 60，batch 32，L1，RMSprop，100 epochs，lr=.001，momentum=.9 |
| 多步 | 只递归输入预测值，lead 1–6，最终相加 |
| 评价 | 原始 PDO 上 Pearson R / RMSE / MAE；同日期、配对种子 |
| 基线 | Persistence、训练期 BIC AR、plain GRU；额外分量 AR、SI ARIMA(6,0,5) 对照 |

论文明确确认的设置与从修改过的本地脚本继承的设置已在 [方法审计](audit/method_audit.md) 中区分。**不是宣称已恢复作者未提供的全部实现。**

## 实际计分日期

主比较模拟独立测试段的分解与 60 个月输入，并统一 A/B 的有限值掩码。13 点主实验的 421 个共同起点为 1984-12 至 2019-12；lead 1 首个目标为 1985-01，lead 6 最后目标为 2020-06。**测试数据块始于 1979，不等于从 1979 第一月起都有计分。** 六点敏感性实验的 431 个共同起点为 1984-05 至 2020-03，不能与主实验未经日期对齐直接相减。

`results/operational/` 补充从 1978-12 起点开始的 B/C/GRU/AR/Persistence 业务评价：可以使用训练期已经观测到的历史，lead 1 共 504 个观测配对、lead 6 共 499 个，每个 lead 最后目标都是 2020-12。这些日期与主表不同，不应直接相减。

CSV 的月初日期只是月份标签；起点 t 指 t 月观测可用以后，不表示月初即可知道整月 PDO。实际历史发布时滞另属数据版本问题，当前资料不能检验。

`paper_cutoff_sensitivity.csv` 在同一模型下限制日期，模拟 PDO 也截止主文 SST 数据所述的 2020-08，再删除末端半窗口的分解日期。确切 PDO 截止月仍存在资料歧义。

## 阅读输出

- `results/REPORT_zh.md`：完整中文科学报告；`results/REPORT.md` 为简要英文结果。
- `results/table_A.csv`：居中复现与 Qin Table 1 三指标逐 lead 比较。
- `results/table_B.csv`：居中 vs 因果，效应量、种子 CI、时间块 CI、配对检验。
- `results/table_C.csv`：居中 vs expanding real-time causal。
- `results/metrics.csv` / `summary.csv`：每个种子与 mean/std/95% seed CI。
- `results/significance.csv`：配对 bootstrap、Wilcoxon、t-test、Holm 校正。
- `results/block_length_sensitivity.csv`：12/24/60 个月时间块敏感性。
- `results/predictions/seed_XX.npz`：各模型逐起点逐 lead 预测、raw truth、实际日期、T/S/R 分量预测。
- `results/checkpoints/`、`training/`：210 个网络的权重与损失轨迹。
- `audit/leakage_diagnostic.json`：默认参数、脉冲响应权重、原始观测支持、未来扰动检验。
- `audit/LEAKAGE_PROOF.md`：只用“历史”居中特征即可精确取回未来目标的恒等式；13 点方案可取回 lead 1–6，六点解释可取回 lead 1–3。
- `figures/fig1...fig4...png`：要求的四张图；另有基线比较图。

正值均表示居中方法更有利：`ΔR=R_centered−R_causal`，`ΔRMSE=RMSE_causal−RMSE_centered`，`ΔMAE=MAE_causal−MAE_centered`。

**种子置信区间只反映固定测试记录上的训练随机性。** 时间块 bootstrap 单独报告气候序列抽样的不确定性；两者不可混同。图 4 默认使用时间块 CI。单个确定性基线仅记为 1 次拟合，不把重复值当作 30 个独立实验。

## 已验证的实现事实

主实验 `m=13`：13 个权重均为 1/13，支持 t−6..t+6，未来权重共 6/13。季节项按 12 个日历月份从训练期估计。实现等价于 `seasonal_decompose(train, period=12, filt=np.ones(13)/13, two_sided=True)` 的训练期结果。

六点敏感性实验：`period=6` 的 statsmodels 默认滤波其实是 **7 个点**，权重 `(1,2,2,2,2,2,1)/12`，支持 t−3 到 t+3；未来权重共 5/12。`two_sided=False` 仅平移同一七点滤波，**并不等于六点等权尾随均值**。

严格性限于给定的历史 PDO 指数记录；没有历史数据版本与发布时滞档案，不能把它称为完整的历史实时业务验证。主实验的 13 点 A/B 滤波幅频响应相同而相位不同；分量表示及其学习问题也会改变；对论文原始 skill 的定量归因需要同时核对复现接近程度及尚未明确的超参数。

## 数据来源

[Qin et al. (2022)](https://doi.org/10.1029/2021GL096479)；用户提供的主文及 SI；[NOAA ERSST v5 PDO](https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat)；[statsmodels 文档](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html)。

下载器默认复用已冻结数据，只有显式 `--force` 才刷新。NOAA 当前版本与本地历史 CSV 在 1854–2020 有 28 个月的小幅差异，最大绝对差 0.02；不能声称已取得作者当年的完全相同数据版本。
