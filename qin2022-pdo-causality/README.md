# Qin2022 GRL Comment Reproducibility

Independent reconstruction of Qin et al. (2022), *Deep Learning for Multi-Timescales Pacific Decadal Oscillation Forecasting*: https://doi.org/10.1029/2021GL096479.

本仓库检验月尺度 PDO 预测对非因果预处理的敏感性。主实验按 Supporting Information 的公式取 **k=6、m=13**，比较 13 点等权 centered 与 causal trailing；另含 expanding preprocessing、EWMA、独立 GRU 和简单基线。这是独立重建与方法敏感性分析，不是已经认证的原文 Table 1 精确复现。

当前主图：[Figure 1 PNG](figures/figure1.png) · [矢量 PDF](figures/figure1.pdf) · [绘图数据](figures/figure1_data.csv) · [图注](figures/README.md)。图 1a 只保留 **Qin et al. SI centered** 和 **Causal trailing** 两行；图 1b/c 包含本次同日期 plain GRU 与原文 GRU 参考值。

## 主要结果

| 六个月指标 | Centered SGRU | Causal trailing SGRU | 同日期 plain GRU | Qin 报告 GRU |
|---|---:|---:|---:|---:|
| R | 0.848 | 0.310 | 0.447 | 0.506 |
| RMSE | 0.686 | 1.153 | 1.043 | 1.008 |
| MAE | 0.555 | 0.930 | 0.837 | 0.801 |

本次结果是 30 seeds 的逐模型评分均值，不是先平均预测再评分的 ensemble。Centered–causal 的六个月 ΔR 为 0.538，24-month block-bootstrap 95% CI 为 [0.385, 0.743]。Expanding 和 EWMA 的六个月 R 分别为 0.319、0.410。在本次重建中，centered SGRU 相对 plain GRU 的平均性能优势未在 causal trailing 条件下保留。

原文报告值只作背景对照，不与本次结果直接作配对显著性检验。图 1d 的区间不检验 SGRU–GRU 差异。替换滤波器也改变相位、分量定义和学习问题；这些结果不能唯一量化原文性能中有多少比例来自未来信息。30 seeds 是同一气候记录上的训练随机性，并非 30 个独立气候样本。这里的 causal 指预测起点可用信息，不是气候机制的因果推断。

## 目录

```text
qin2022-pdo-causality/
├── README.md, CITATION.cff, environment.yml, requirements.txt
├── .gitignore, .gitattributes
├── data/                 冻结 PDO、原始下载、来源、SHA-256
├── src/                  统一 API 与保留的原实现
├── experiments/          各实验入口
├── results/              主统计、敏感性、基线、operational_dates
├── predictions/          centered / causal / plain_gru / expanding / ewma
├── checkpoints/          centered / causal / plain_gru / ewma
├── figures/              figure1.png / figure1.pdf / figure1_data.csv
├── verification/         验证报告、测试日志、文件清单、运行记录
├── manuscript_tables/    table_S1.csv ... table_S9.csv
├── tools/, tests/        导出、绘图、核查及测试
├── audit/                历史方法与计算环境审计
├── results_ewma/         原始 EWMA 产物
├── results_window6/      period=6、六相位季节项敏感性
├── results_season12/     period=6、12 月季节项敏感性
└── manuscript/           历史稿件及当前材料索引
```

原始 `results*/predictions`、`checkpoints`、`training`、`compute` 路径保留，使旧脚本继续工作；顶层分类目录是经过数组/张量核对的模型视图，映射见 [artifact_mapping.json](verification/artifact_mapping.json)。`src/__init__.py` 是 Python 包入口。

## 环境

分析、权重推理和 CPU 参考训练使用 Python 3.12.7 与 requirements.txt 中的版本，核查环境为 PyTorch 2.12.1+cpu。

```shell
conda env create -f environment.yml
conda activate qin2022-pdo-causality
```

也可在 Python 3.12 环境运行 `python -m pip install -r requirements.txt`。存档的完整 30-seed 训练实际使用 **Python 3.7.1 / PyTorch 1.10.0+cu113 / CUDA 11.3 / RTX A5500 Laptop GPU**。两种环境不能混为一谈。详见 [GPU_REPRODUCTION.md](audit/GPU_REPRODUCTION.md)、各 `results*/environment.json` 和 `compute/cuda_environment.json`。跨后端从头训练不承诺逐比特相同；从存档权重重新预测可以直接核查。

## 三种运行层次

在仓库根目录执行，无需重新下载 NOAA 数据。

**1. 检查与重建公开材料，不训练模型：**

```shell
python tools/verify_release.py
python experiments/run_all.py --mode assets
python tools/verify_snapshot.py
```

`assets` 生成分类视图、结果表、Tables S1–S9 和 Figure 1。再生成 PDF 的时间元数据等可能改变字节哈希。完成修改后可用 `python tools/write_manifest.py` 明确建立新清单；新清单不能用来声称原交付快照仍未改变。

**2. 从存档权重重建预测并核对，不重新拟合网络：**

```shell
python experiments/run_all.py --mode replay --seeds 30 --output reproduction_runs/replay
```

各实验也可以单独运行：

```shell
python experiments/run_primary_centered.py
python experiments/run_primary_causal.py
python experiments/run_plain_gru.py
python experiments/run_expanding_preprocessing.py
python experiments/run_ewma_robustness.py
python experiments/run_shorter_filter_sensitivity.py
python experiments/run_endpoint_intervention.py
python experiments/run_baselines.py
```

默认输出到 Git 忽略的 `reproduction_runs/`；入口拒绝覆盖存档目录。`--help` 给出参数。Baseline 入口重新拟合 Persistence/AR/component-wise AR；额外 ARIMA(6,0,5) 的旧入口及存档结果保留在 `experiments/arima_paper_baseline.py` 和 `results/arima_paper_baseline/`。

**3. 从头运行独立网络 CPU 参考训练：**

```shell
python experiments/run_all.py --mode train --seeds 30 --epochs 100 --output reproduction_runs/cpu
```

此流程训练 centered、causal、plain GRU、EWMA；expanding 使用新 causal 权重，endpoint 使用新 centered 权重，不另外训练网络。短滤波的两种季节项设置也运行重训。完整 CPU 流程可能耗时较长。快速验证可改为 `--seeds 1 --epochs 1 --output reproduction_runs/smoke`，其分数不能替代正式结果。

新 CPU 入口保存逐 seed 预测、权重/损失和均值/SD；正式 bootstrap 区间来自存档 30-seed 实验。`assets` 与 `replay` 不会重新抽样或重新训练网络。对新预测计算区间时使用 `src.bootstrap.block_inference` 与 `src.bootstrap.seed_inference`，不可混用存档区间。旧完整流程见 [README_legacy.md](README_legacy.md)。

重新计算统计也提供了独立入口：

```shell
python experiments/recompute_inference.py --output reproduction_runs/statistics
python experiments/recompute_inference.py --run-root reproduction_runs/cpu --output reproduction_runs/cpu_statistics
```

默认重新抽样 2,000 次时间块、10,000 次种子；包含 causal、expanding、EWMA 对照。可用 `--comparators causal plain_gru` 增加 centered–GRU 配对比较。新 Monte Carlo 区间可能与存档区间略有差异，其运行参数单独记录。

## 方法与计分日期

- 数据块：training 1854–1978；testing 1979–2020。主重建先划分再分解。
- Centered：t−6…t+6，每点 1/13，未来权重合计 6/13；causal trailing：t−12…t，每点 1/13。
- A/B 季节项与缩放参数只用训练期估计。三条独立单层 10-unit GRU，60 月历史、batch 32、L1、RMSprop；100 epochs、lr=.001、momentum=.9 是明确记录的重建设置。
- 一步输出后递归预测 1–6 月，后续 lead 只输入先前预测，不使用未来真值。
- Primary：421 个共同起点，1984-12…2019-12。测试块始于 1979 不等于每个月都有完整历史与可评分端点。
- Expanding：起点内重估季节项和缩放，固定训练期 causal 网络；不是每月重训。
- EWMA：α=1/7，warm-up 为 12 月；平均年龄与白噪声方差增益匹配 trailing，不是所有频率响应相同。
- 时间区间：2,000 次配对 circular block bootstrap，主块长 24 月，12/60 月为敏感性。种子 bootstrap 10,000 次及 Wilcoxon/t-test 独立报告。

`results/operational_dates/` 的额外业务日期方案不与 421 起点主结果直接相减。NOAA 输入是回溯指数快照，不能检验历史发布时滞、修订或 EOF 数据版本。参见 [数据说明](data/README.md)、[Tables S1–S9](manuscript_tables/README.md)。

## 验证与引用

```shell
python -m unittest discover -s tests -v
python tools/verify_release.py --manifest
python tools/restore_batch_orders.py --verify-only
```

记录见 [verification.json](verification/verification.json) 和 [reproduction_log.txt](verification/reproduction_log.txt)。压缩批次顺序数组无需为推理解压；重跑原 GPU 包前可执行 `python tools/restore_batch_orders.py`，恢复后核对原始 SHA-256。

项目作者、ORCID 和公开仓库 URL 尚未提供。`CITATION.cff` 是标注为草稿的元数据，补齐作者后才能作为完整的软件引用记录。Qin 原文列于 references，不被当作本仓库作者。本次目录整理不包含 Git 提交或远程发布。
