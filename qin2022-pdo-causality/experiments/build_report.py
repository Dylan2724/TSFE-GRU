"""Chinese scientific synthesis generated from completed, verified CSV outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    primary=ROOT/'results'
    s=pd.read_csv(primary/'summary.csv')
    sig=pd.read_csv(primary/'significance.csv')
    families={'SI公式：13点 / 12相位':primary,
              '六点解释 / 6相位':ROOT/'results_window6',
              '六点解释 / 12相位':ROOT/'results_season12'}
    for name,path in families.items():
        manifest=json.loads((path/'evaluation_manifest.json').read_text())
        assert manifest['n_seeds']==30,name
    def get(model,lead,metric='R',table=s):
        return table[(table.model==model)&(table.lead==lead)&(table.metric==metric)].iloc[0]
    lines=['# Qin et al. 2022 PDO 复现与非因果预处理检验','',
        '已完成主实验及两组敏感性实验，每组均为 30 个配对随机种子、100 epochs。主实验严格采用用户确认的补充材料公式：k=6、m=13；季节项为 12 个日历月份。六点解释单独作为敏感性分析。全部正式统计使用同一 GPU 后端，未混用 CPU 对照子集。','',
        '**主要判断：居中分解存在确切的未来信息依赖；移除该依赖后，本次 SGRU 的 skill 大幅下降。** 但按 SI 字面公式得到的曲线不能数值复现原文 Table 1，因此不能把主实验的差值直接解释为“原文报告值中有多少完全由泄漏造成”。两种窗口解释的差异是重要复现发现；未公开的其他实现细节也可能影响数值。','',
        '## 1. 原始输入中已包含未来目标','',
        'statsmodels 默认 `two_sided=True`。m=13 时，T_t 包含 t−6…t+6，所有权重为 1/13，未来权重合计 6/13。训练/测试先分开分解能够避免跨数据集混用，却不能避免每个测试起点内部的未来信息依赖。删除整个测试序列的末端也不能解决中间起点的问题。','',
        '更强的证据是以下恒等式，对 L=1,…,6 成立：','',
        '$$y_{t+L}=13(T_{t+L-6}-T_{t+L-7})+y_{t+L-13}.$$','',
        '右侧所有特征时间标签均不晚于 t，但能够精确取回未来观测。本地随机序列测试及 PDO 验证的最大还原误差约 10^-14。六点解释也可精确还原未来 1–3 月。这些是“泄漏 oracle”，不是合法预测，未作为有效 baseline 使用。完整推导见 [LEAKAGE_PROOF.md](../audit/LEAKAGE_PROOF.md)。','',
        '## 2. 主实验的 30 种子结果','',
        '训练数据块为 1854–1978，测试数据块为 1979–2020；标准化仅拟合训练期。A/B 保持相同训练目标、60 月历史、初始种子和批次顺序；三条 GRU 各为单隐藏层 10 单元、batch 32、L1、RMSprop，一步训练、六步递归。','',
        '表中为 R 的 mean ± SD；各 lead 使用 421 个共同起点（1984-12 至 2019-12）。起点需要测试段内完整历史及可用分解端点，所以并非每个 1979–2020 月份都进入主表。完整原始单位 MAE/RMSE 与 CI 在 Table A/B/C CSV 中。','',
        '| Lead | Qin报告 | 居中 A | 因果 B | 实时 C | plain GRU |',
        '|---:|---:|---:|---:|---:|---:|']
    reported=[.949,.964,.944,.822,.725,.645]
    for lead in range(1,7):
        cells=[]
        for model in ['SGRU-centered','SGRU-causal','SGRU-rolling','GRU']:
            r=get(model,lead);cells.append(f'{r["mean"]:.3f} ± {r["std"]:.3f}')
        lines.append(f'| {lead} | {reported[lead-1]:.3f} | '+' | '.join(cells)+' |')
    lines+=['','## 3. 差异及不确定性','',
        '以下 ΔR 为居中减因果；ΔRMSE/ΔMAE 为因果减居中。正值都表示居中更有利。CI 为配对 24 月时间块 bootstrap 的 95% 区间（2000 次），反映固定已训练模型下测试序列的抽样不确定性；另有 10000 次配对种子 bootstrap、Wilcoxon 及 t-test。不能把 30 个种子当作 30 份独立气候记录。','',
        '| Lead | ΔR [时间块95%CI] | ΔRMSE | ΔMAE |',
        '|---:|---:|---:|---:|']
    for lead in range(1,7):
        d=sig[(sig.comparison=='SGRU-causal')&(sig.lead==lead)].set_index('metric');r=d.loc['R']
        lines.append(f'| {lead} | {r.delta_mean:.3f} [{r.time_ci_low:.3f}, {r.time_ci_high:.3f}] | '
                     f'{d.loc["RMSE","delta_mean"]:.3f} | {d.loc["MAE","delta_mean"]:.3f} |')
    p=sig[sig.comparison=='SGRU-causal'].wilcoxon_holm_p.max()
    lines+=['',f'A/B 的 18 个 lead×metric 检验经 Holm 校正后，种子 Wilcoxon p 均不大于 {p:.3g}。'
        '12、24、60 月块长的 ΔR 区间均保持正值。种子检验与时间块检验的统计含义不同；完整数值见 significance.csv 和 block_length_sensitivity.csv。','',
        '## 4. 基线与固定模型检查','',
        '在本次设置下，移除非因果预处理后，SGRU 相对于 plain GRU、AR、Persistence 的相关系数优势消失；尤其较长 lead 的因果 SGRU 更弱。这不证明所有因果 SGRU 架构均不如这些基线，而是当前论文式结构与训练设置下的结果。','',
        '线性分量 AR 也出现明显的居中优势，说明问题不限于 GRU。SI 指定的 ARIMA(6,0,5) 已单独按训练期拟合，随后只递推更新状态，不重估参数。','',
        '| Lead | Persistence | AR | ARIMA(6,0,5) | 分量AR-居中 | 分量AR-因果 |',
        '|---:|---:|---:|---:|---:|---:|']
    arima=pd.read_csv(primary/'arima_paper_baseline/metrics.csv')
    for lead in range(1,7):
        cells=[get(m,lead)['mean'] for m in ['Persistence','AR']]
        cells.append(arima[arima.lead==lead].R.iloc[0])
        cells.extend(get(m,lead)['mean'] for m in ['SAR-centered','SAR-causal'])
        lines.append('| '+str(lead)+' | '+' | '.join(f'{v:.3f}' for v in cells)+' |')
    fixed=pd.read_csv(primary/'fixed_model_intervention/metrics.csv').groupby('lead').R.mean()
    lines+=['','固定 A 网络，仅将每个起点尚不可计算的末端六个趋势替换为最后可用趋势、重算残差后，R 为：'
        +'、'.join(f'{v:.3f}' for v in fixed)+ '。该检查避免了重新训练，但存在末端表示改变造成的输入分布偏移，不能把全部下降唯一归因于一个泄漏通道。','',
        '## 5. 实时 C 与完整测试期','',
        'C 每个起点仅访问 y_1,…,y_t，重新估计尾随趋势、季节模板和 min/max；网络权重保持 1979 年前训练值，不是每月重训。C 与 B 的结果接近。','',
        'results/operational 另外用已知训练期历史初始化 1978-12 起点，从而覆盖 1979–2020 目标月：lead 1 有 504 对观测，lead 6 有 499 对，各 lead 末目标均为 2020-12。采用 lead-specific 有限目标掩码，未用未来真值递推。它与主表的评价日期不同，不直接计算跨表差值。','',
        '实时性仅相对于冻结的 NOAA PDO 记录；没有作者当年的发布版本、SST修订与EOF构建档案，不能称作完整历史实时预测验证。','',
        '## 6. 窗口解释与数值复现差异','',
        'SI 嵌入公式明确为 m=2k+1、月尺度 k=6；本地最初的 statsmodels 包装器却把 freq 直接当作 period。六点 period 默认产生七个带半端点权重的观测，与十三点等权滤波不同。此外，period=6 自带六相位季节项，而 SI 的文字描述指向十二个日历月份。两类差异不能忽略。','',
        '以下比较已将三组结果重新对齐到完全相同的预测起点，避免原始日期掩码差异影响判断：','',
        '| Lead | Qin报告 | SI 13点/12相位 | 6点/6相位 | 6点/12相位 |',
        '|---:|---:|---:|---:|---:|']
    interpretations=pd.read_csv(primary/'interpretations/summary_common_origins.csv')
    for lead in range(1,7):
        cells=[]
        for family in ['SI m=13, S=12','m=6, S=6','m=6, S=12']:
            q=interpretations[(interpretations.family==family)&(interpretations.model=='SGRU-centered')&
                (interpretations.lead==lead)&(interpretations.metric=='R')]
            cells.append(float(q['mean'].iloc[0]))
        lines.append(f'| {lead} | {reported[lead-1]:.3f} | '+' | '.join(f'{v:.3f}' for v in cells)+' |')
    lines+=['','六点解释更接近原文前 1–3 月的高相关及随后下降形态；按 SI 字面公式的十三点结果不同。'
        '这支持“实现描述存在需澄清之处”，但不足以证明窗口参数是复现偏差的唯一原因。不能据此断言作者具体用了哪个参数，更不能选择最接近的单个 seed 作为复现成功证据。','',
        '## 7. 适合如何表述科学结论','',
        '按预先提出的判断框架，本次控制实验属于“差异很大”：H1 得到精确验证，A/B/C 差异在多种不确定性处理下稳健，且因果版本不再保有对普通基线的优势。可以作出强的方法学结论，但应保留对原论文实际实现及数值归因的限定。','',
        '> Centered decomposition encodes future PDO observations in nominally historical predictors and materially inflates hindcast skill in the controlled reproductions. The window specification must be clarified before attributing a precise fraction of the originally reported skill to this preprocessing.','',
        '建议 Comment 同时呈现数学泄漏证明、30 种子配对差异、线性模型对照和窗口定义歧义；不应把本次十三点实验的 ΔR 直接从 Qin Table 1 的 R 中扣除，也不应把窗口歧义包装成已经完全恢复原代码。','',
        '## 8. 可复现性边界','',
        '- NOAA 当前快照与用户本地旧 CSV 有 28 个月微小差异，最大 0.02；下载和文件 SHA256 已冻结。',
        '- 学习率 .001、100 epochs、momentum .9、min-max [-1,1] 继承用户提供的脚本，非主文明确给出的全部细节。',
        '- 主文 SST 数据截止 2020-08，PDO 的确切截止月不完全明确；已提供截止日期敏感性表。',
        '- 13点与6点滤波除未来支持之外，也改变相位和频率响应。固定模型检查补充了证据，但也引入端点分布变化。',
        '- 所有统计基于本次固定训练期和固定历史指数；不包含训练气候重抽样或历史数据版本不确定性。',
        '- 未采用测试集调参、择优挑种子或挑检查点。正式结果固定为全部 30 个种子的第 100 epoch。','',
        '完整方法核对见 [method_audit.md](../audit/method_audit.md)，运行说明见 [README.md](../README.md)。']
    (primary/'REPORT_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote',primary/'REPORT_zh.md')

if __name__=='__main__':
    main()
