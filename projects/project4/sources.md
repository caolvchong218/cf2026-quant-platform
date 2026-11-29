# Project4 来源与证据登记

检索日期：2026-11-29。历史事件日期为 **2024-08-28 至 2024-08-30**，不是检索当周。
仅摘录本题必要的事实并自行分析，不保存或转载完整新闻正文。相同公司公告的官网和新闻分发站版本算同一份材料，不当成两份独立证据。

| ID | 资料及类型 | 使用位置与能支持的判断 |
| --- | --- | --- |
| S1 | NVIDIA, *NVIDIA Announces Financial Results for Second Quarter Fiscal 2025*, 2024-08-28，公司一手公告 | 发布时点、财报所属季度、营业收入、GAAP/非GAAP口径及后续指引；不是投资者预期调查 |
| S2 | Arsheeya Bajwa / Reuters, *Nvidia fails to impress growth-hungry investors, shares fall*, 发布2024-08-28，更新2024-08-29，新闻报道 | 预期差、盘后反应、Blackwell交付不确定性等当时的解释；评论不等于已经识别的因果效应 |
| S3 | Yahoo Finance, *NVIDIA Corporation (NVDA) Stock Historical Prices & Data*，历史行情表 | 四个交易日的开盘价与未复权收盘价；从可见检索表格人工转录到CSV，程序不自动下载行情 |
| S4 | Reuters, *Dow closes at record high, Nvidia falls after forecast*, 2024-08-29 18:38 EDT，MarketScreener转载 | 当天大盘和个股的对照；文章正文中的历史涨跌才用于分析，页面旁栏2026年实时行情不采用 |
| S5 | Aswath Damodaran, *Valuation: Approaches & Discounted Cash Flow Models*, NYU Stern，作者教学资料 | 现金流口径与折现率匹配：股权现金流配股权资本成本；不能把风险现金流直接按无风险利率折现 |
| S6 | NumPy developers, *numpy_financial.npv*, 官方库文档 | 复用现成NPV实现；数组第0项对应时刻0，一年后的100应输入[0,100] |

## 可直接打开的来源

- S1（带首发时间）：https://www.globenewswire.com/news-release/2024/08/28/2937384/0/en/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2025.html
- S1（公司官网核对）：https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2025/default.aspx
- S2：https://www.investing.com/news/stock-market-news/nvidia-forecasts-thirdquarter-revenue-above-estimates-3591882
- S3：https://finance.yahoo.com/quote/NVDA/history/
- S3（实际返回历史表的检索入口）：https://finance.yahoo.com/quote/NVDA/history/?fr=yhssrp_catchall&period1=917015400&period2=1794497116
- S4：https://www.marketscreener.com/quote/index/DOW-JONES-INDUSTRIAL-4945/news/Dow-closes-at-record-high-Nvidia-falls-after-forecast-47766513/
- S5：https://pages.stern.nyu.edu/~adamodar/New_Home_Page/lectures/approach.html
- S6：https://numpy.org/numpy-financial/latest/_api_stubs/numpy_financial.npv.html
- S6代码仓库：https://github.com/numpy/numpy-financial

## 数据与证据边界

1. S1新闻分发页明确为2024-08-28 16:20 ET，当日纽约实行夏令时（UTC−4），对应北京时间2024-08-29 04:20。美国常规收盘16:00早于公告；公司电话会在17:00，不能拿电话会时点代替首发时间。
2. S3价格是美元/股、2024年6月拆股后的单位，选用Close而非Adj Close。四行数据在同一短窗口，计算简单价格收益，不含费用、不含滑点，也不等于可交易策略收益。CSV值来自检索工具展示的历史表；直接再次打开该网站返回429，未声称完成原始行情文件自动下载。
3. S2所述盘后跌幅约6%是报道中的盘后观察，不与次日常规收盘跌幅6.3848%混用。
4. S4的大盘对照仅排除“所有股票同幅下跌”这一极端解释；没有估计beta、异常收益置信区间或多事件因果模型。
5. 第二问的100、105、110、期限与利率全部为教学假设；未把它们标注为英伟达的现金流、资本成本或估值。
