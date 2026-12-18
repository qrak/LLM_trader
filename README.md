# Semantic Signal — an LLM trading agent that reads the market as text and keeps memory of its closed trades

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Tests](https://img.shields.io/badge/tests-3%2C782-brightgreen)](tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Read this in:** **English** · [Polski](docs/i18n/README.pl.md) · [中文](docs/i18n/README.zh.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Deutsch](docs/i18n/README.de.md) · [Português](docs/i18n/README.pt.md) · [Русский](docs/i18n/README.ru.md)

![The live dashboard: the account's gain since the first trade, the current decision and the run cost](docs/assets/dashboard-overview.webp)

**Semantic Signal** is an experimental trading agent. On each closed candle it sends market indicators, news and closed-trade memory to a text model, then validates the answer with deterministic risk rules. Charts are for the dashboard and Discord, not model input. The public results below are simulated; optional order forwarding requires a separate executor.

[Live dashboard](https://semanticsignal.qrak.org) · [Trade ledger](https://qrak.org/results/) · [How a cycle works](https://qrak.org/story/) · [Documentation](docs/README.md)

## Results

<!-- numbers:start -->
**Window:** 2026-09-20 → 2026-12-06 (78 days), BTC/USDC, 4h candles, 10 000 USDC simulated capital.
**Source:** the bot's own ledger, frozen at [`results/2026-12-08/`](results/2026-12-08); `python scripts/results_report.py --data-dir results/2026-12-08` reprints every bot number below; the buy & hold column is fetched live from Binance klines.

| metric | bot | buy & hold |
|---|---|---|
| Return (gross) | **+0.65%** (+$65.01) | **-25.67%** |
| Closed trades | 25 (25 counted) + 8 excluded (fill unverified or never executed) | — |
| Win rate | 52.0% (13W / 12L) | — |
| Profit factor | 1.58 | — |
| Sharpe / Sortino (per trade, not annualized) | 0.21 / 0.35 | — |
| Max drawdown | -0.35% | — |
| Best / worst trade | +7.29% / -8.68% | — |
| Inference cost | $8.26 (14.8M in / 5.8M out tokens) | — |
| Net after inference | +$56.75 | — |
| Analyses | 304 cycles, median 226 s, $0.0089 each | — |

![Bot vs buy-and-hold over the same window](docs/assets/results-vs-btc.png)

Over those 78 days the bot returned +0.65% while the underlying fell 25.67%. That is
26.3 percentage points on 25 counted trades — not evidence of an edge.
The return does not deduct trading fees. The statistics exclude eight pairs whose fill could not
be verified against the real market or whose entry never executed. The bot numbers above come from that frozen snapshot,
not from the live ledger, so they do not move with every cycle the bot runs.
Method, per-trade table and the reproduction command:
`python scripts/results_report.py --data-dir results/2026-12-08`.
<!-- numbers:end -->

<!-- bench:start -->
## Reproducible benchmark

`python scripts/replay_bench.py --data-dir results/2026-12-08` replays the frozen ledger against 5 mechanical exit and entry rules on the same 4h candles. No network, no API key.

| arm | trades | win rate | return | net of fees | profit factor | max drawdown |
|---|---|---|---|---|---|---|
| As booked (model exits) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| Initial stop and target held to the booked exit | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| Close after 6 bars without a new extreme | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| Trail 2 x ATR(14) from the initial stop, no target | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Donchian 20/10 breakout with a 2 x ATR(14) stop | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| Buy and hold over the same window | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

Random entries with the same geometry reach p5 -0.48%, p50 +0.02%, p95 +0.66%.

Method, per-trade table and limits: [`results/bench/report.md`](results/bench/report.md).
<!-- bench:end -->

## Quick start

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; on Windows run install.cmd
```

The installer needs no Docker and no administrator rights. It detects the system and CPU, creates a private
Python 3.13 environment and configures paper trading on `127.0.0.1`. No embedding model is downloaded or loaded:
trade memory is ranked deterministically by declared entry conditions, evidence and recency.

Manual installation is still supported:

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # tracked templates; edit provider if needed
cp keys.env.example keys.env  # or export one provider key; `provider = custom` on a local server needs none
python start.py               # dashboard at http://localhost:8000
```

Python **3.13.x** only, one API key (or any local OpenAI- or Anthropic-compatible server).
Platform support and the full secret table: [docs/SETUP.md](docs/SETUP.md).

## Learn more

- [Features and implementation](docs/FEATURES.md) · [Configuration](docs/CONFIGURATION.md) · [Local settings panel](docs/SETTINGS_PANEL.md)
- [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

Test suite: 3,782 collected.

```bash
python -m pytest tests -q  # 3,782 tests, ~37 s
```

## License

[MIT](LICENSE.md). Experimental software, not financial advice; paper results do not establish profitability.
