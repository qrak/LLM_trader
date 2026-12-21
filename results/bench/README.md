# How to use the replay benchmark

`scripts/replay_bench.py` replays one frozen ledger snapshot against mechanical entry and exit rules
on frozen 4h candles, and writes `bench.json`, `report.md` and the block between `<!-- bench:start -->`
and `<!-- bench:end -->` in the repository `README.md`.

It reads the snapshot, the candle file, and the repository's live `[demo_trading] transaction_fee_percent`
from `config/trading.ini`; no network, no API key, no model call. The only command that touches the
network is `--freeze`, which downloads the candles once.

## What it answers

- Did the exit the model chose beat a fixed stop and target on the same trades?
- Would a trailing stop or a stale-position rule have done better on the same window?
- How do those numbers compare with a textbook Donchian breakout, buy and hold, and random entries
  with the same stop and target distances?
- Are the booked exits even consistent with the candles they are supposed to come from?

It does not answer "would the model have made money on other data": every model decision was taken
once, live, and is replayed as recorded.

## Requirements

Python 3.13 with the repository requirements installed, the frozen snapshot under `results/<date>/`,
and `results/bench/BTCUSDC-4h.json`. Nothing else.

## Run it

```bash
python scripts/replay_bench.py --data-dir results/2026-12-08            # print the report
python scripts/replay_bench.py --data-dir results/2026-12-08 --write    # regenerate the committed files
python scripts/replay_bench.py --data-dir results/2026-12-08 --check    # verify the committed files
```

`--data-dir` defaults to the newest `results/<date>/` that holds a `trade_history.db`.

`--check` is the gate and runs in CI and in the pre-commit hook. It rebuilds the three outputs in
memory and exits 1 when any of them differs from what is committed, when the candle file no longer
matches the sha256 recorded in `bench.json`, or when the README markers are missing.

## Read the output

The arm table has one row per rule:

| column | meaning |
|---|---|
| trades | closed trades the arm took in the window; every arm except Donchian and buy and hold takes the ledger's own entries |
| win rate | share of trades with a positive result |
| return | gross, in percent of the snapshot's initial capital |
| net of fees | the same after 0.075% fee and 0.05% slippage on both sides of every trade |
| profit factor | sum of wins over sum of losses, gross |
| sharpe | per trade, not annualised, the same formula `statistics.json` uses |
| max drawdown | deepest peak-to-trough move of the arm's equity curve |

`as_booked` reuses the ledger's exit prices, so it reproduces the published statistics and is the
reference every other row is compared against. The random-entry section re-enters each booked trade
at a random candle with the same side, stop distance, target distance and holding length: its p5/p50/p95
bracket says how much of the booked result could be luck of timing.

## Flags

| flag | effect |
|---|---|
| `--data-dir PATH` | snapshot to replay; defaults to the newest `results/<date>/` |
| `--market ID` | market selector for the live ledger when `--data-dir` is not passed; mutually exclusive with `--data-dir` |
| `--candles PATH` | candle file; defaults to `results/bench/BTCUSDC-4h.json` |
| `--out-dir PATH` | where `bench.json` and `report.md` go; defaults to `results/bench/` |
| `--readme PATH` | file whose bench block is rewritten; defaults to the repository `README.md` |
| `--write` | rewrite all three outputs |
| `--check` | exit 1 when a rerun differs from the committed outputs |
| `--freeze` | download the candles for the snapshot window once and print their metadata; `--write` records the sha256 in `bench.json` |
| `--validate` | report booked exits that sit outside their own candle; always exits 0 |
| `--help` | the same list from argparse |

## Routine tasks

### Publish a new snapshot

```bash
python scripts/snapshot_results.py                                    # freeze the live ledger
python scripts/replay_bench.py --data-dir results/<date> --freeze     # new candles for the new window
python scripts/replay_bench.py --data-dir results/<date> --write      # regenerate the outputs
python -m pytest tests -q && python scripts/check_claims.py --pytest  # full gates
```

Commit `results/bench/` and `README.md` with the change. One candle file serves one snapshot: the
window is derived from the snapshot, so replaying a later snapshot against older candles fails with
`trade <id> falls outside <candle file>`. Re-freeze instead of widening the horizon.

### When `--check` fails

The message names the file. `--write` fixes it, but only after the change that moved the numbers is
understood: a new snapshot, a new rule, or a candle file whose sha256 changed. Never edit
`bench.json`, `report.md` or the README block by hand; the next `--check` overwrites nothing and
fails again, and a hand-edited table is a claim nobody verified.

### When `--validate` lists trades

Those trades closed at a price the 4h candle never traded, which happens when the ledger recorded a
protective-order fill from a thin book. The report lists them in its Limits section on purpose. Do not
drop them from the snapshot: the published statistics count them, so filtering them here would make
the benchmark disagree with the README.

### Add a new exit rule

1. Subclass `ExitPolicy` in `scripts/replay_bench.py` with a `key`, a `label` and `simulate`.
2. Add it to the `policies` list in `main()`.
3. Add one test to `tests/domain_infra/test_replay_bench.py` that pins its exit on a hand-written
   candle series.
4. `python scripts/replay_bench.py --data-dir results/<date> --write`, then the full gates.

New arms cost one `--write`; there is no per-rule command line switch, because every arm has to be
in the committed table for a reader to compare them.

## Guardrails

- `results/bench/` is not a ledger snapshot and has no manifest. Snapshot directories stay immutable;
  these three files are regenerated on purpose.
- The candle file is the only frozen market input. Changing it changes every arm, so it carries its
  sha256 in `bench.json` and a mismatch is a hard failure.
- Fee comes from the repository's live `config/trading.ini` (`[demo_trading] transaction_fee_percent`);
  slippage is the constant `SLIPPAGE_RATE = 0.0005` in the script. Change them only together with a new
  `--write`, so the table and the cost sentence never disagree.

## Troubleshooting

| symptom | cause | action |
|---|---|---|
| `sha256 ... differs from the recorded` | the candle file was replaced or edited | re-freeze with `--freeze` if the change is intended, otherwise restore the file |
| `trade <id> falls outside <path>` | snapshot window is not covered by the candle file | run `--freeze` for that snapshot |
| `is missing` on `trade_history.db` | `--data-dir` points at a directory that is not a snapshot | pass `results/<date>` |
| `--check` fails only on the README | the bench markers were removed or the block edited | restore the markers, then `--write` |
| every arm shows the same number | the snapshot has too few trades or the candle file starts after the window | check `--validate` and the snapshot window printed at the top of `report.md` |

## What this does not cover

- Decisions on data the model never saw: that is a backtest with one API call per candle, not a
  replay.
- Intrabar ordering beyond "stop before target when a bar spans both".
- Order-book effects, funding, liquidation or exchange downtime.
- Statistical significance: 25 counted trades over 78 days. The table is a comparison, and the report
  says so in its Limits section.
