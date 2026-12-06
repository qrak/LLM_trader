# Semantic Signal — an LLM trading agent that reads the market as text and keeps memory of its closed trades

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Tests](https://img.shields.io/badge/tests-3%2C374-brightgreen)](tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Read this in:** **English** · [Polski](docs/i18n/README.pl.md) · [中文](docs/i18n/README.zh.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Deutsch](docs/i18n/README.de.md) · [Português](docs/i18n/README.pt.md) · [Русский](docs/i18n/README.ru.md)

![The live dashboard: the account's gain since the first trade, the current decision and the run cost](docs/assets/dashboard-overview.webp)

**Semantic Signal** is an experimental trading agent. On each closed candle it sends market indicators, news and closed-trade memory to a text model, then validates the answer with deterministic risk rules. Charts are for the dashboard and Discord, not model input. The public results below are simulated; optional order forwarding requires a separate executor.

[Live dashboard](https://semanticsignal.qrak.org) · [Trade ledger](https://qrak.org/results/) · [How a cycle works](https://qrak.org/story/) · [Documentation](docs/README.md)

## Results

<!-- numbers:start -->
**Window:** 2026-09-20 → 2026-11-25 (67 days), BTC/USDC, 4h candles, 10 000 USDC simulated capital.
**Source:** the bot's own ledger, frozen at [`results/2026-11-27/`](results/2026-11-27); `python scripts/results_report.py --data-dir results/2026-11-27` reprints every bot number below; the buy & hold column is fetched live from Binance klines.

| metric | bot | buy & hold |
|---|---|---|
| Return (gross) | **+0.71%** (+$70.78) | **-25.67%** |
| Closed trades | 23 (23 counted) + 8 excluded (fill unverified or never executed) | — |
| Win rate | 52.2% (12W / 11L) | — |
| Profit factor | 1.91 | — |
| Sharpe / Sortino (per trade, not annualized) | 0.31 / 0.74 | — |
| Max drawdown | -0.25% | — |
| Best / worst trade | +6.29% / -2.67% | — |
| Inference cost | $7.77 (12.2M in / 5.3M out tokens) | — |
| Net after inference | +$63.01 | — |
| Analyses | 235 cycles, median 256 s, $0.0095 each | — |

![Bot vs buy-and-hold over the same window](docs/assets/results-vs-btc.png)

Over those 67 days the bot returned +0.71% while the underlying fell 25.67%. That is
26.4 percentage points on 23 counted trades — not evidence of an edge.
The return does not deduct trading fees. The statistics exclude eight pairs whose fill could not
be verified against the real market or whose entry never executed. The bot numbers above come from that frozen snapshot,
not from the live ledger, so they do not move with every cycle the bot runs.
Method, per-trade table and the reproduction command:
`python scripts/results_report.py --data-dir results/2026-11-27`.
<!-- numbers:end -->

<!-- bench:start -->
## Reproducible benchmark

`python scripts/replay_bench.py --data-dir results/2026-11-27` replays the frozen ledger against 5 mechanical exit and entry rules on the same 4h candles. No network, no API key.

| arm | trades | win rate | return | net of fees | profit factor | max drawdown |
|---|---|---|---|---|---|---|
| As booked (model exits) | 23 | 52.17% | +0.71% | +0.46% | 1.91 | -0.25% |
| Initial stop and target held to the booked exit | 23 | 56.52% | +0.66% | +0.41% | 1.94 | -0.30% |
| Close after 6 bars without a new extreme | 23 | 56.52% | +0.40% | +0.15% | 1.46 | -0.40% |
| Trail 2 x ATR(14) from the initial stop, no target | 23 | 56.52% | +0.84% | +0.59% | 2.30 | -0.30% |
| Donchian 20/10 breakout with a 2 x ATR(14) stop | 14 | 7.14% | -0.54% | -0.69% | 0.61 | -0.98% |
| Buy and hold over the same window | 1 | 0.00% | -25.67% | -25.92% | 0.00 | -25.67% |

Random entries with the same geometry reach p5 -0.44%, p50 +0.08%, p95 +0.61%.

Method, per-trade table and limits: [`results/bench/report.md`](results/bench/report.md).
<!-- bench:end -->

## Quick start

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
cp config/config.ini.example config/config.ini  # tracked template; edit provider if needed
cp keys.env.example keys.env  # or export one provider key; `provider = custom` on a local server needs none
python start.py               # dashboard at http://localhost:8000
```

Python **3.13** only, ~3 GB of disk, one API key (or any local OpenAI- or Anthropic-compatible server). Platform launchers,
Windows quirks and the full secret table: [docs/SETUP.md](docs/SETUP.md).

## Learn more

- [Features and implementation](docs/FEATURES.md) · [Configuration](docs/CONFIGURATION.md) · [Local settings panel](docs/SETTINGS_PANEL.md)
- [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

Test suite: 3,374 collected.

```bash
python -m pytest tests -q  # 3,374 tests, ~57 s
```

## License

[MIT](LICENSE.md). Experimental software, not financial advice; paper results do not establish profitability.
