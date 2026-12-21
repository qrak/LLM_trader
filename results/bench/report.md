# Replay benchmark

Snapshot `results/2026-12-08`: 25 counted trades, 8 excluded, window 2026-09-20 to 2026-12-06.
Candles `results/bench/BTCUSDC-4h.json` (529 bars, sha256 `acd8d806ea73d7f2...`).
Costs: 0.075% fee and 0.05% slippage per side, two sides a trade.
Usage, flags and routine tasks: [README.md](README.md).

```
python scripts/replay_bench.py --data-dir results/2026-12-08
```

## Arms

| arm | trades | win rate | return | net of fees | profit factor | sharpe | max drawdown |
|---|---|---|---|---|---|---|---|
| As booked (model exits) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | 0.21 | -0.34% |
| Initial stop and target held to the booked exit | 25 | 56.00% | +0.73% | +0.46% | 1.79 | 0.27 | -0.30% |
| Close after 6 bars without a new extreme | 25 | 56.00% | +0.55% | +0.28% | 1.47 | 0.19 | -0.40% |
| Trail 2 x ATR(14) from the initial stop, no target | 25 | 56.00% | +1.07% | +0.80% | 2.23 | 0.33 | -0.30% |
| Donchian 20/10 breakout with a 2 x ATR(14) stop | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.03 | -0.98% |
| Buy and hold over the same window | 1 | 0.00% | -42.90% | -43.15% | 0.00 | 0.00 | -42.90% |

## How each arm is simulated

- **As booked** takes the ledger's own exit price and time, so it reproduces the published statistics; it is the reference every other arm is compared against.
- **Initial stop and target** keeps the stop and target recorded on the entry row, ignores later stop updates and model exits, and ends at the booked exit candle.
- **Stale exit** closes at the first 4h close in profit after the given number of bars without a new extreme in the trade's direction.
- **ATR trail** starts at the recorded stop, ratchets by ATR on every close and has no target.
- **Donchian** enters on a close beyond the entry-period high or low and leaves on the opposite exit-period extreme or its ATR stop; one position at a time.
- **Buy and hold** holds the first candle's open to the last candle's close over the same window.

## Random entries

Each booked trade is re-entered at a uniformly random 4h candle in the window with the same side, the same stop and target distances and the same holding length, over 1000 seeds. Percentiles of the total return:

- p5 -0.48% - p50 +0.02% - p95 +0.66%
- the booked result sits at the 95th percentile.

## Per trade

| id | side | as_booked | initial_brackets | stale_exit_6 | atr_trail_2 |
|---|---|---|---|---|---|
| 1 | LONG | -2.06% | +0.89% | +0.89% | +0.89% |
| 2 | LONG | +4.06% | +4.06% | +4.52% | +4.52% |
| 12 | LONG | -2.60% | -2.49% | -1.71% | -1.54% |
| 17 | LONG | -0.28% | -0.23% | -0.23% | -0.23% |
| 19 | LONG | -0.99% | -1.36% | -2.29% | -1.36% |
| 21 | LONG | -1.12% | -1.12% | -1.21% | -1.12% |
| 27 | SHORT | +3.45% | +0.44% | +0.44% | +0.44% |
| 31 | SHORT | +2.04% | +2.04% | +2.33% | +2.33% |
| 37 | SHORT | +0.07% | +0.28% | +0.28% | +0.28% |
| 55 | SHORT | +1.93% | +1.49% | +1.49% | +1.49% |
| 58 | SHORT | +2.25% | +2.23% | +4.76% | +4.76% |
| 61 | LONG | -1.11% | +0.26% | +0.26% | +0.26% |
| 63 | SHORT | -1.08% | -1.03% | -1.29% | -1.03% |
| 65 | SHORT | -1.14% | -1.17% | -2.16% | -1.17% |
| 69 | SHORT | +5.21% | +5.14% | +5.88% | +5.88% |
| 72 | SHORT | +5.08% | +5.01% | +4.72% | +4.72% |
| 77 | SHORT | -1.06% | -0.88% | -0.88% | -0.88% |
| 80 | SHORT | +6.29% | +5.44% | +0.56% | +5.44% |
| 89 | SHORT | +0.30% | +1.02% | +1.02% | +1.02% |
| 92 | SHORT | -2.67% | -2.71% | -3.55% | -2.71% |
| 94 | SHORT | +0.19% | -1.28% | -1.28% | -1.28% |
| 97 | SHORT | -1.97% | -1.96% | -3.26% | -1.96% |
| 99 | SHORT | +4.40% | +4.36% | +4.27% | +4.27% |
| 102 | SHORT | +7.29% | +7.29% | +11.06% | +11.06% |
| 104 | SHORT | -8.59% | -5.43% | -7.25% | -5.43% |

## Limits

- 25 counted trades over 78 days is a thin sample: this is a comparison, not evidence of an edge.
- A bar that spans both the stop and the target is scored as a stop loss, so the simulated arms are not flattered by intrabar ordering.
- Exit-policy arms start at the first candle that opens after the booked entry timestamp and end at the candle containing the booked exit. The Donchian control and buy-and-hold use the snapshot window's day span (midnight of the first date to midnight after the last date).
- The Donchian control leaves on 4h closes only, without an intrabar stop.
- Net of fees subtracts the configured fee and slippage on both sides of every trade.
- The booked exits of trades [1, 27, 55, 80] sit outside their own 4h candle: the ledger recorded a protective-order fill at a price these candles never traded. Every arm above replays the same candles, so those trades are the one place where the booked result and the candle data disagree.
