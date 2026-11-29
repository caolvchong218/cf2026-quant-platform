# CF2026 Project4：我怎样理解股市

**当前版本：Q1–Q2基础工作完成，Q3按用户要求留待之后补充。尚未提交Blackboard。**

- [报告 PDF](report/CF2026_Project4_基础工作稿.pdf)
- [可编辑 LaTeX](report/report.tex)
- [题目逐项对应](REQUIREMENTS.md)
- [来源与数据口径](sources.md)
- [真实计算输出](results/results.json)
- [回来后只需回答的Q3问题](Q3_待补问题.md)

Q1选取NVIDIA在2024-08-28发布财报、次日股价下跌的历史事件；核对信息时点，区分业绩增长与预期修正，比较大盘与产品交付解释。Q2以数学中的导数和Taylor展开分析现金流折现与久期，给出可复算的反例和适用边界。

这里的第一、二问是AI辅助形成的研究与写作稿，数值脚本已经实际运行。没有替用户声称独立阅读、个人交易或完成Q3。

## 复算

在仓库根目录使用Python 3.11或更新版本（本次实际运行Python 3.13）：

```powershell
python -m pip install -r projects/project4/requirements.txt
python projects/project4/analyze.py
python -m unittest discover -s projects/project4/tests -v
```

脚本复用`numpy-financial`，不需要API密钥或网络行情。`data/nvda_event_prices.csv`只有四行人工转录的公开历史价格；不读取已有平台的私有数据、模拟账户或后台交易服务。

`results.json`保留完整精度，报告按展示精度四舍五入。图与CSV由脚本生成，`results/discount_rows.tex`直接供报告引用。年度有效折现率以小数输入（3%为0.03），不是连续复利率。

## 编译报告

需XeLaTeX（含ctex、xurl、booktabs）及Windows宋体/微软雅黑：

```powershell
Set-Location projects/project4/report
xelatex -interaction=nonstopmode -halt-on-error -jobname=CF2026_Project4_基础工作稿 report.tex
xelatex -interaction=nonstopmode -halt-on-error -jobname=CF2026_Project4_基础工作稿 report.tex
```

其他系统可把源码中的宋体/微软雅黑改成已安装的Noto CJK字体。当前依赖版本与测试结果见`results/verification.json`。

## 当前交付边界

第三题和个人最终意见仍待补充。Q1是事件复盘，不是通过统计检验识别的因果效应；Q2是机制算例，不是个股估值或投资建议。公开资料的首发时间、转载时间、检索时间分别记录；不使用后续信息冒充事前判断。
