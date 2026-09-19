# Qin et al. (2022) Comment v1 — 交付索引

本稿基于原论文与 SI、既有 30-seed 复现实验和新增 30-seed EWMA 对照。遵循用户已确认的 **SI k=6，m=13**；六点 `period=6` 仅作敏感性分析。保留旧稿 `comment_qin2022.md`，本次新稿为 `comment_v1.*`。

## 阅读顺序

1. [英文 Comment Markdown](<comment_v1.md>) 与同目录 `comment_v1.docx`：英文正式初稿，摘要、PLS、三节正文、参考文献和主图。Word 数学公式为可编辑 OMML。
2. [结论强度判定](<conclusion_strength.md>)：重建中的影响为 Major；原文精确归因尚未解决。
3. [证据矩阵](<evidence_matrix.md>)：原文页码、SI XML 定位和全部 lead 的 R/RMSE/MAE、SD、CI、p 值与效应量；全精度数字见 `evidence_statistics.csv`。
4. [五篇 GRL Comment 体例分析](<grl_comment_style_analysis.md>)：每篇 15 项；五篇身份从此前讨论恢复，以期刊及出版全文转载核查，并非声称找到了本地 PDF。
5. [反方审稿检查](<devils_advocate_review.md>)：20 项质疑、响应与仍存限制。
6. [逐句审计](<claim_audit.md>)：112 条陈述，标明 Directly demonstrated / Supported / Suggested；不保留未经证实的归因作为结论。
7. [补充材料](<supporting_information.md>)：完整方法、表 S1–S6、不同滤波解释及 EWMA 细节。

## 主图

[600-dpi PNG](<figure1_v1.png>)；[矢量 PDF](<figure1_v1.pdf>)。

四面板依次为 13 点滤波支持域、R、RMSE、ΔR 的 95% 配对时间块区间。R/RMSE 的阴影是 seed SD，ΔR 的误差线是时间块 CI，二者不混同。原文 Table 1 仅在 R 面板作为参考，未暗示完全复现。

## 最关键的科学结果

共同 421 个起报时刻、30 个配对种子下，六个月 R 为 centered .848、causal trailing .310、expanding-preprocessing .319、EWMA .410。主 A/B ΔR=.538，24 月块 95% CI=[.385,.743]；centered−EWMA ΔR=.438，CI=[.310,.611]。重建中的优势变化明显，但滤波相位、分量定义、未知原作者参数和资料版本限制了对原文精确数值的归因。C 固定训练期网络，只逐起报点更新预处理，不能写成逐月重训或历史资料版本业务回放。

## 验证与复现

`build_v1_assets.py` 从结果 CSV 生成图和完整证据表，并核验 EWMA 的初始权重、batch 顺序、训练样本、评价日期与真值配对；从保存的预测独立重算全部 180 个 EWMA lead×seed 结果。浮点重算最大差异为 2.7e-7，远小于稿中保留的小数精度。`audit_v1.py` 生成逐句证据表。`build_v1_docx.py` 从 Markdown 构建 Word，使用 Codex bundled Python 和 Microsoft MathML→OMML 转换。

`v1_verification.json` 记录数值核验和文件哈希；`qa_report.json` 记录 Word 检查。标准 `render_docx.py` 因缺少 `soffice.exe` 失败后，使用隐藏的独立 Word 实例导出检查版 PDF，再通过 bundled pypdfium2 渲染。最终六页均已目视检查，公式、图注和分页清晰。QA PDF/PNG 为内部检查文件，不是额外交付稿。

正文约 1,546 词、摘要 142 词，约 4.57 PU；依据五篇体例和约 5 PU 的 Comment 指引压缩，没有为凑 1,800–2,500 词扩充背景。计数及所采用口径见体例分析与 verification 文件。

## 投稿前需要由作者补齐

作者、单位、通信信息及真实的利益冲突/资助声明尚未提供，未代填。Open Research 明确标记永久公开归档及其标识尚待完成，未声称已发布数据或代码。本文是可核查的初稿，不是已提交或已获编辑认可的稿件。
