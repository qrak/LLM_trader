# Frozen ledger snapshots

Each directory here is one immutable copy of the bot's runtime ledger, taken with
`python scripts/snapshot_results.py`. `manifest.json` records the capture time, the source directory
and the `sha256` of every file, so a copy can be checked instead of trusted.

```
python scripts/snapshot_results.py                          # writes results/<UTC date>/
python scripts/snapshot_results.py --verify results/<date>   # re-hashes it, exit 1 on any difference
python scripts/results_report.py --data-dir results/<date>   # reprints the numbers the README quotes
```

The snapshot is what the public numbers are generated from: `claims.json` is regenerated with
`--data-dir results/<date>`, and the site's `src/data/ledger.json` comes from the same directory. That
is why the README table, the results page and `claims.json` cannot disagree — see
[docs/PUBLIC-NUMBERS.md](../docs/PUBLIC-NUMBERS.md).

A snapshot is never edited and never deleted, except that `publish_public_numbers.py --force`
removes and rewrites the same day's directory. A new snapshot means a new directory and a new
`claims.json`; the live market data under `data/` stays out of git.

## What is inside

| file | contents |
|---|---|
| `statistics.json` | the ledger totals the bot last wrote |
| `api_costs.json` | per-provider inference cost and token counts |
| `trade_history.db` | every recorded decision, plus the post-mortems |
| `metrics/cycles.jsonl` | one line per analysis cycle: `ts`, `signal`, `latency_ms`, plus outcome and cost fields |
| `manifest.json` | capture time, source path, `sha256` and size of each file |

The ChromaDB brain (`data/markets/<market_id>/trading/brain_<pair>_<timeframe>/`), the logs and
the backups stay under the market's `data/markets/<market_id>/trading/` tree (legacy: `data/trading/`):
they are the bot's working state, not the ledger the numbers come from.

## The benchmark directory

`bench/` is not a snapshot: it is the replay of one snapshot against mechanical rules, kept apart
because a snapshot's `manifest.json` rejects any file it did not capture.

| file | contents |
|---|---|
| `README.md` | step-by-step usage: run it, read the table, refresh a snapshot, fix a failed check |
| `BTCUSDC-4h.json` | the frozen 4h candles the replay runs on, `[open_ms, open, high, low, close, volume]` |
| `bench.json` | the ledger window, the candle sha256, the cost model and one metrics row per arm |
| `report.md` | method, arm table, random-entry distribution, per-trade table and limits |

```bash
python scripts/replay_bench.py --data-dir results/<date> --write   # regenerate all three and the README block
python scripts/replay_bench.py --data-dir results/<date> --check   # fail when they differ from a rerun
python scripts/replay_bench.py --freeze                            # download the candles once; --write stores their sha256
```

The replay reads the snapshot and the candles and nothing else: no network, no API key, no LLM call.
Its first arm re-exits at the ledger's own prices, so it reproduces the published statistics; every
other arm is a mechanical rule on the same window.
