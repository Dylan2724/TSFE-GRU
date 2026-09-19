# Comment 初稿说明

## 稿件定位

本稿是针对 Qin et al. (2022) 的英文研究评论，采用标准标题 **Comment on “Deep Learning for Multi-Timescales Pacific Decadal Oscillation Forecasting” by Qin et al.**。它以补充材料的数学公式为主证据，以独立重建实验量化实际影响，没有把用户修改过的本地代码当作原作者发布代码。

正文约 1,321 个英文词，摘要 139 词，附一张主图、补充方法及五张补充表。将摘要、通俗摘要、数据声明和图注也计入，粗略篇幅约为 4.48 publication units；这是脚本估算，不代替期刊正式计数。具体统计及数值核对分别保存在 `manuscript_checks.json`、`claim_checks.csv`。

## 核心论证

第一，补充材料明确写的是 k=6、m=2k+1，因此主实验采用 13 点居中平均，不能把“monthly k=6”直接写成“6 点平均”。在此公式下，不晚于起报时刻的分量时间标签仍然包含未来信息。更强的证据是恒等式：

\[
y_{t+L}=13(T_{t+L-6}-T_{t+L-7})+y_{t+L-13},\quad L=1,\ldots,6.
\]

这表明输入表示已经编码了未来六个月的目标。它不是合法预报方法，也不意味着三个 GRU 一定学会了这一恒等式。

第二，30 个配对种子的独立重建中，六个月 R 从 0.848 降到 0.310，ΔR=0.538，24 个月时间块 bootstrap 的 95% 区间为 [0.385, 0.743]。因果版本在该实验中也失去了相对 plain GRU、Persistence 和 ARIMA 的优势。该结果足以支持“信息可用性对性能和模型排名有实质影响”。

第三，正文主动交代没有精确复现 Table 1。`period=6` 的敏感性实验虽然更接近原文短 lead 曲线，但不能据此认定原作者使用了该参数。居中与尾随滤波的差异还涉及时间相位、分量表示和训练问题；固定模型末端修正也存在输入分布变化。因此没有把全部性能差异等同于原文中可唯一归因于泄漏的比例。

## 建议保留的结论力度

稿件的结尾要求原作者澄清滤波参数、季节周期、末端处理和数据版本，并在逐起报时刻可用的信息约束下重新评估。在此之前，已报告的优势不足以证明同等的业务预测能力。

对应的中文核心结论是：**原文描述的居中分解违反逐起报时刻的信息可用性约束；控制重建显示该约束对预测性能有显著实质影响，因此需要重新检验所报告的预测优势。**

不宜写成“原文全部 skill 来自泄漏”“我们精确推翻了 Table 1”或“深度学习不能预测 PDO”。正文也没有把月尺度实证结论直接推广到年尺度结果。

## 文件

- `comment_qin2022.md`：英文正文、摘要、Key Points、Plain Language Summary、图注、参考文献。
- `supporting_information.md`：完整方法、边界与不确定性说明、五张补充表。
- `figure1_comment.png` / `figure1_comment.pdf`：三面板主图，分别展示滤波信息范围、预测 R、配对 ΔR 及时间块置信区间；PDF 为矢量输出。
- `build_manuscript_assets.py`：从现有结果生成图、表和数值核对记录，不重新训练模型。

主图 (b) 阴影是种子间一个标准差，(c) 误差棒是时间块 bootstrap 的 95% 区间，两者不能混称。正文模型分数均为逐种子评分后取均值，不是预测集合均值的评分。

## 投稿前需要作者补全的内容

作者姓名、单位、贡献、资助和利益声明尚未提供，故未编造。Open Research 中显式保留公共归档待办；目前没有仓库 DOI，也没有声称代码和数据已经公开上传。公共归档后需要补充正式数据及软件引用。

AGU 的公开文章类型说明将 **Comment** 与 **Commentary** 分开：Comment 约五个 publication units，并说明 GRL 自 2023 年 1 月起接收 Comments and Replies。本稿按 Comment 的紧凑篇幅撰写；不是采用六个 units 的 Commentary 规则。最终类别、篇幅及原文发表时间是否影响受理仍由编辑决定，本稿没有声称已经取得投稿资格确认。[AGU 文章类型说明](https://www.agu.org/publish%20with%20agu/publish)

AGU 的格式要求说明摘要、Key Points、数据软件可用性声明及 AI 使用透明性。当前摘要少于 150 词，三条 Key Points 均不超过 140 个字符。正式稿应在人工审查后如实披露 AI 协助代码、分析和写作的范围；不能预先声称作者已完成尚未进行的独立审核。[AGU 格式要求](https://www.agu.org/publications/authors/journals/text-graphics-requirements)

可在作者审核完成后据实修改使用的披露草案：

> OpenAI Codex assisted with implementation of the reproducibility analysis, preparation of figures and tables, and drafting of the manuscript. The authors reviewed the source materials, mathematical derivations, code, numerical results, and final text and take responsibility for the work.

最后一句仅在作者实际完成这些审核之后保留。本次只生成本地初稿，没有向期刊或原作者发送任何材料。
