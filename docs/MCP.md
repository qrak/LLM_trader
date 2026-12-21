# Read-only MCP server over the trade ledger

`src/mcp_tools/history_server.py` exposes the bot's own SQLite ledger and the brain's stored trades to
an MCP client (Claude Desktop, Cursor, VS Code Copilot, any SDK host). It has three tools and no way
to write:

| tool | arguments | returns |
|---|---|---|
| `recent` | `symbol`, `action`, `limit` (default 20, capped at 200) | the newest `trade_history` rows: timestamp, symbol, action, confidence, price, stop loss, take profit, position size, quote amount, quantity, fee |
| `stats` | `symbol`, `days` (default 30) | coverage of the window (rows, first and last timestamp) plus decision counts per action |
| `similar_context` | `context` (a condition document, see below), `limit` (default 5, capped at 50) | stored closed trades ranked by `condition_match_score`, each with direction, outcome, P&L, timestamp, market context and the entry reasoning |

`stats` counts decisions, **not** outcomes: it is the shape of what the bot did, not a win rate.
The win rate lives in [`results/`](../results) and `claims.json`, where it is computed from closed
trades only.

`similar_context` ranks the stored closed trades with the same `condition_match_score` the prompt uses,
without any embedding model: it reads the market's `data/markets/<market_id>/trading/brain_<pair>_<timeframe>/chroma.sqlite3`
(legacy single-market `data/trading/brain_*/chroma.sqlite3`) read-only and
scores every stored trade's condition fields against the document you pass. Numeric conditions match
within tolerance (ADX ±5 points, RSI ±7, choppiness ±10, MFI ±10, trend strength ±10, CMF ±0.10) and
categorical ones — including sentiment and order book — require the same label, so this tool compares
up to fourteen conditions (fifteen when the document includes ATR%).
It scores every stored closed trade without the prompt's recency window, so it can surface an older
trade the prompt would not have considered. The document format is the one the prompt uses, so the score is
comparable with the `[CONDITION MATCH %]` labels in the bot's own recall block:

```
BEARISH + High ADX + RSI=30 Vol=MEDIUM MACD=BEARISH BB=LOWER VolState=NORMAL STrend=Bearish Chop=50
```

A trade needs at least four comparable conditions to score; the others report `condition_match: null`
and sink below the scored ones.

## Install and run

The server is optional: the bot does not import it and does not need it at runtime.

```bash
pip install -r requirements-mcp.txt          # mcp>=1.9,<2 — 2.x moves FastMCP out of mcp.server
python -m src.mcp_tools.history_server --db data/markets/<market_id>/trading/trade_history.db
```

`--db` is required and must point at the bot's ledger — `data/markets/<market_id>/trading/trade_history.db`,
or `<data_dir>/markets/<market_id>/trading/trade_history.db` with a custom `[directories] data_dir`
(legacy single-market `data/trading/trade_history.db`). Nothing else is configurable, and there is no
network listener — the transport is stdio, started by the client.

## Client configuration

```json
{
  "mcpServers": {
    "llm-trader-history": {
      "command": "python",
      "args": ["-m", "src.mcp_tools.history_server", "--db", "data/markets/<market_id>/trading/trade_history.db"],
      "cwd": "/absolute/path/to/LLM_trader"
    }
  }
}
```

## Why it cannot damage the book

- Every query opens the database with `mode=ro` and sets `PRAGMA query_only = ON`, so a write fails
  inside SQLite instead of relying on the caller to behave.
- `similar_context` opens the Chroma database the same way and never writes to it; the brain is
  updated only by the bot's own learning loop.
- `limit` is clamped to 200 rows, and the three tools have no parameters that reach a file path.
- There is no write tool, no order tool and no config tool. Adding one would put an LLM between the
  ledger and the exchange, which is exactly what the risk pipeline and the separate executor exist
  to prevent.

## Tests

```bash
python -m pytest tests/domain_infra/test_mcp_history.py -q
```

The reader is covered against a temporary database. `requirements-dev.txt` installs the optional
`mcp` extra, so the `build_server` test runs in CI; a runtime-only install does not need it.
