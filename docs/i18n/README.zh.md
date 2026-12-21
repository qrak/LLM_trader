# Semantic Signal — 一个把市场当作文本阅读、并记住已平仓交易的 LLM 交易智能体

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![测试](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![许可证: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**其他语言版本：** [English](../../README.md) · [Polski](README.pl.md) · **中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Deutsch](README.de.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![实时仪表盘：账户自首笔交易以来的收益、当前决策与本次运行成本](../assets/dashboard-overview.webp)

**Semantic Signal** 是一个实验性交易智能体。每根 K 线收盘时，它把市场指标、新闻和已平仓交易的记忆发送给文本模型，然后用确定性的风险规则校验答案。图表只用于仪表盘和 Discord，不是模型输入。下方公开结果均为模拟结果；可选的订单转发需要单独的执行器。

[实时仪表盘](https://semanticsignal.qrak.org) · [交易账本](https://qrak.org/results/) · [一轮循环如何运作](https://qrak.org/story/) · [文档](../README.md)

## 结果

<!-- numbers:start -->
**窗口：** 2026-09-20 → 2026-12-06（78 天），BTC/USDC，4h K 线，10 000 USDC 模拟资金。
**来源：** 机器人自己的账本，冻结在 [`results/2026-12-08/`](../../results/2026-12-08)；`python scripts/results_report.py --data-dir results/2026-12-08` 可重新打印下面的每一个机器人数字；买入并持有列实时从 Binance K 线获取。

| 指标 | 机器人 | 买入并持有 |
|---|---|---|
| 收益（毛） | **+0.65%**（+$65.01） | **-42.90%** |
| 已平仓交易 | 25（计入 25 笔）+ 8 笔被排除（成交未核实或从未成交） | — |
| 胜率 | 52.0%（13 胜 / 12 负） | — |
| 盈利因子 | 1.58 | — |
| 夏普 / 索提诺（按单笔交易，未年化） | 0.21 / 0.35 | — |
| 最大回撤 | -0.35% | — |
| 最佳 / 最差交易 | +7.29% / -8.68% | — |
| 推理成本 | $8.26（输入 14.8M / 输出 5.8M tokens） | — |
| 扣除推理成本后的净额 | +$56.75 | — |
| 分析次数 | 304 个循环，中位数 226 秒，每次 $0.0089 | — |

![同一窗口内机器人与买入并持有的对比](../assets/results-vs-btc.png)

在这 78 天里，机器人收益 +0.65%，而标的下跌了 42.90%。在 25 笔计入的交易上，
这相当于 43.5 个百分点——并不构成存在优势的证据。
收益未扣除交易手续费。统计排除了八组交易对：其成交无法与真实市场核对，
或其入场从未执行。上述机器人数字来自那份冻结快照，
而非实时账本，因此不会随着机器人运行的每一个循环而变动。
方法、逐笔交易表和复现命令：
`python scripts/results_report.py --data-dir results/2026-12-08`。
<!-- numbers:end -->

<!-- bench:start -->
## 可复现的基准测试

`python scripts/replay_bench.py --data-dir results/2026-12-08` 在同一批 4 小时 K 线上，把冻结的账本与 5 条机械化的出场和入场规则进行回放对比。无需联网，也无需 API 密钥。

| 方案 | 交易数 | 胜率 | 收益 | 扣除手续费后的净额 | 盈利因子 | 最大回撤 |
|---|---|---|---|---|---|---|
| 按实际记录（模型出场） | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| 初始止损与目标持有至实际记录的出场点 | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| 6 根 K 线未创新高/新低后平仓 | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| 从初始止损起按 2 x ATR(14) 跟踪止损，无目标价 | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Donchian 20/10 突破，配 2 x ATR(14) 止损 | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| 同一窗口内买入并持有 | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

采用相同几何结构的随机入场达到 p5 -0.48%、p50 +0.02%、p95 +0.66%。

方法、逐笔交易表和局限：[`results/bench/report.md`](../../results/bench/report.md)。
<!-- bench:end -->

## 快速开始

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS；Windows 上运行 install.cmd
```

安装程序不需要 Docker，也不需要管理员权限。它会检测系统和 CPU，创建一个私有的
Python 3.13 环境，并在 `127.0.0.1` 上配置模拟交易。不会下载或加载嵌入模型：
交易记忆按已声明的入场条件、证据和最近程度进行确定性的排序。

仍支持手动安装：

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows： .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # 受版本管理的模板；如有需要请修改 provider
cp keys.env.example keys.env  # 或导出一个 provider 密钥；本地服务器上 `provider = custom` 不需要任何密钥
python start.py               # 仪表盘位于 http://localhost:8000
```

仅支持 Python **3.13.x**，一个 API 密钥（或任何兼容 OpenAI 或 Anthropic 的本地服务器）。
平台支持和完整密钥表：[docs/SETUP.md](../SETUP.md)。

## 了解更多

- [功能与实现](../FEATURES.md) · [配置](../CONFIGURATION.md) · [本地设置面板](../SETTINGS_PANEL.md)
- [参与贡献](../../CONTRIBUTING.md) · [智能体指引](../../AGENTS.md) · [安全](../../SECURITY.md) · [更新日志](../../CHANGELOG.md)

测试套件：共收集 3,816 个测试。

```bash
python -m pytest tests -q  # 3,816 个测试，约 37 秒
```

## 许可证

[MIT](../../LICENSE.md)。实验性软件，非财务建议；模拟结果不能证明盈利能力。
