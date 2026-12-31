# Features in detail

The README keeps one line per feature; this page is the full description, written as
implementation notes. Every number here is checkable in the file named next to it.

## Brain with memory

`src/trading/brain.py`, `src/trading/vector_memory.py`, `src/trading/vector_memory_rules.py`

ChromaDB stores closed-trade experiences, semantic rules and blocked-trade friction. Before
each decision the bot retrieves — and injects into the prompt — a bounded slice:

- the **3 nearest past trades**,
- win rate and average P&L over every comparable trade above the **50% condition match** (up to 200 candidates),
- the **3 highest-ranked learned rules** (ranked by a blend, see below),
- up to **5 condition-ranked post-mortem lessons** (90-day TTL, deduplicated by verdict),
- the confidence-calibration and direction-bias summaries, the active risk profile, the
  per-regime performance block and up to **5 recent blocked-entry rejections** with their
  thesis text.

No block grows with the size of the store; nothing else from the database is injected.

Closed trades are stored locally in ChromaDB as documents and metadata; no embedding model is
loaded and no embedding API is called. The prompt ranks past trades by declared entry-condition
match and recency. Selected trade context is part of the decision prompt and is sent to the
configured inference provider if that provider is remote.

The historical MAE reference is the largest observed drawdown of at least five winning trades
with valid drawdown metadata; its sample count travels with it. It is not a guaranteed safe
limit, not an automatic SL floor and not a reason to widen a stop. Missing or invalid
observations never count as a zero drawdown.

Prompt size is bounded by `[prompt_budget]`: 100,000 estimated tokens per request, a 50,000
token brain context and a 10% model-window safety margin, counted with the shared `TokenCounter`
(`cl100k_base` estimates). Oversized contexts drop whole
lower-priority blocks while keeping the current position, risk instructions, response format and
recent lessons; if protected material still cannot fit, no request is sent.

## Raw OHLCV in the prompt

`src/analyzer/formatters/ohlcv_formatter.py`

The prompt builder can include analysis, daily and weekly OHLCV as a plain CSV block
(`time,open,high,low,close,volume`, oldest first, UTC). The analysis table is capped at
**60 closed candles**, the daily table at **30**, and the weekly table at **26**. The separate daily
table is included only for a sub-daily analysis frame.
Indicators run on the full 999/365/300 candles; only the table is capped.

The tables give the model the last close, window high and low, position inside a
range and candle direction as data rather than precomputed indicators. No decision rule requires
them; they answer questions the numeric blocks do not precompute.

The tables are one of the first optional sections the prompt budget drops (second in
`PromptBudgetPolicy.OPTIONAL_SECTIONS`, after `### EARLIER CYCLES`).

Console and dashboard show the section as `<truncated>` (`truncate_ohlcv_section`): the model gets
every row, the human gets the rest of the prompt. `logs/Bot/<date>/Bot.log` keeps the full text.

## Long-term range in Windows

`src/analyzer/market_metrics_calculator.py`

`### Windows` carries a `180d` row built from daily candles because 999 4h candles cover only
~166 days; the row is labelled by its real coverage (`90d` on a token with 90 days of history).
The rows are computed in Python, so they survive the prompt budget dropping the raw tables. Every period row also carries
`LAST CLOSE only (not live): <price> at NN% of this window` — where the last close sits between
that period's low and high.

The unit is the configured frame for sub-daily rows and `daily` for the 180d row; the section header
is `### Windows (window high and low are rows of the Price Level Ladder)` and the rows are durations —
`24h`, `2d`, `3d`, `7d`, `30d`, `180d` — never `1D`. This table is the only period summary in the
prompt; `## Market Data` carries no second multi-timeframe summary.

## Swing structure in the prompt

`src/analyzer/pattern_engine/indicator_patterns/structure_patterns.py`

With no picture in the prompt, "lower highs" has to arrive as text. The engine reports a
`structure` category from swing pivots (a pivot is a bar that is the extreme of the ±5 bars around
it): `structure_uptrend` (higher high and higher low), `structure_downtrend` (lower high and lower
low), `structure_range` (the two disagree), `break_of_structure_bullish` / `_bearish` (the last close
beyond the most recent pivot) and `double_top` / `double_bottom` (two pivots within half a percent). Each line
carries the levels it compared, so the model can cite them.

The prompt does not use candlestick pattern detectors and makes no claim of a candlestick edge;
swing structure is reported separately.

## Chart for humans, numbers for the model

`src/analyzer/pattern_engine/chart_generator.py`, `src/dashboard/static/modules/price_chart.js`

The bot renders a **1920×1080 PNG** candlestick chart with indicators for the Discord post. The model
never receives it: every request is text, carrying the computed indicator values (65 Numba-compiled
kernels live in `src/indicators`), the price action and the pattern list. The dashboard does not
show that PNG: its Overview draws the same idea interactively from `/api/performance/price`
(server-computed candles for the selected frame (1H/4H/1D) plus the bot's entries and exits, see below).

The render runs as its own `asyncio` task, started before the model call and awaited after it, so it
overlaps the analysis instead of delaying it. Export runs in a thread with a hard timeout and
**three attempts (two retries)**; a failed render keeps the previous Discord image and never affects
the cycle.

## Reflection engine

`src/trading/brain.py`, `src/trading/brain_patterns.py`, `src/trading/vector_memory_rules.py`, `scripts/brain_rule_audit.py`

After every *N* closed trades the system synthesises best-practice, anti-pattern and corrective
rules annotated with a **surprise ratio** — `|realized − expected| / max(|expected|, 0.01)`, where
expected is the take-profit distance — so the model can discount lucky or unlucky outcomes. Rules persist in trade memory and are ranked by a weighted
blend — evidence quality 56%, timeframe-aware freshness 33% minus a
contradiction penalty 11% — so a stale rule can lose its slot to a fresher, better-evidenced
one. A **best-practice** rule must also carry statistical and economic evidence: every closed-trade
pattern group with at least three trades joins the Holm–Bonferroni family regardless of its win
rate or P&L; after the correction at α = 0.05 the group needs at least three wins, 60% win rate,
positive expectancy after costs and a one-sided exact Fisher test against the other closed trades.
The rule text cites the comparison group, `n`, expectancy, p-value and applied threshold; metadata
records `evidence_method = fisher_exact_one_sided`, the baseline rate, p-value, α and timestamp.
A new rule failing the checks is not stored; an active one that stops passing (including below
minimum sample) is re-stored under the same ID with updated text and `evidence_alpha = 0.0`,
keeping its counters, and is withheld from the prompt until it passes again. Rules stored with
binomial evidence are withheld until re-tested. The 5% bound covers one reflection family, not
every test the bot ever ran. At prompt build, candidates that fail the evidence gate, carry
declared `UNKNOWN` conditions, are `ai_mistake` rules outside the non-trending premise, or fall
outside their declared regime/ADX/exit-profile scope are withheld (not rendered as `scope
mismatch`), and `Brain recall:` logs the served, evidence-withheld and scope-suppressed counts
separately. A declared ADX bucket without a current ADX counts as a mismatch; rules with no
declared scope remain eligible.
`rules_served` counts lines that survive the 3-rule limit and the brain budget; if the request
budget later drops the rules section, the recorded served IDs are cleared. The dashboard exposes
`prompt_eligible` separately from `prompt_included`, the latter reflecting the IDs actually served
in the last prompt, with exclusions `evidence`, `scope`, `limit`, `budget` or `not_served`.

Rule matching, lifecycle and feedback share one contract in `src/trading/brain_patterns.py`: a
declared `UNKNOWN` condition is rejected, a declared key with a missing or `UNKNOWN` current value
mismatches, `anti_pattern` requires direction and scope, `ai_mistake` requires declared confidence
plus the non-trending premise, and best-practice scope includes the recorded exit profile
(`exit_profile_key`). Validation feedback updates every matching active rule once per closed-trade
`event_id`, keeping the last 200 ids in `feedback_event_ids`; a repeated event does nothing and a
storage failure is raised for retry. When a `direction|regime` loss group flips between
`anti_pattern` and `corrective`, storing the new rule retires the active sibling with
`auto: superseded by <rule_id>`. `scripts/brain_rule_audit.py` reads a brain store read-only, reports
duplicate families, recomputes reflections on an isolated copy, prints added/removed/changed rules
and verifies the source fingerprint stays unchanged.

## Trade attribution and lesson retry

`src/trading/data_models.py`, `src/managers/risk_manager.py`, `src/trading/position_management.py`,
`src/trading/brain_experience.py`, `src/trading/trading_strategy.py`

Every new position records the v1 attribution contract (`TRADE_POLICY_VERSION = "v1"`):
`policy_version`, `entry_source`, `sl_source`/`tp_source` (`model` or `policy`),
`model_stop_loss`/`model_take_profit`, `initial_stop_loss`/`initial_take_profit`,
`profit_lock_events` for tier changes, `exit_source`/`exit_reason`
and `shadow_rule_id` when a shadow learned rule matched. Persistence round-trips these fields;
positions without them load as `unknown`/`None` (missing data, not zero). RiskManager keeps the model's SL/TP
within the 10% SL / 50% TP safety limits and rejects a new entry below the minimum-SL floor; position updates and profit lock update the
source and event fields.

Closed-trade experience metadata carries the same contract plus `original_sl`/`original_tp`,
`effective_sl`/`effective_tp`, `sl_change`, `profit_lock_*` keys, `sl_atr_multiple`/`tp_atr_multiple`,
`hold_minutes`, `stop_modified_before_exit`, post-exit audit fields, `mfe_r`/`mae_r`/`realized_r`,
`tp_progress_at_peak`, `tp_reached_at_peak`, `pnl_gross_pct`,
`pnl_net_pct`, `pnl_net_quote`, `pnl_currency`, `pnl_costs_complete`, `pnl_entry_fee` and
`pnl_exit_fee`; `pnl_pct` equals `pnl_net_pct` in v1; rows without v1 fields retain only `pnl_pct`.
`Position.realized_pnl()` uses known entry and exit fees in the quote currency.
`exit_source` for a live executor-confirmed CLOSE without a local trigger stays `unknown`; paper
maps `analysis_signal` to `model`, `stop_loss`/`take_profit`/`time_decay` to `policy`, and
executor-side reasons to `executor`. Live statistics report gross P&L; paper statistics report
`pnl_net_*`. `profit_lock_events` records tier
changes only, not every stop move inside a tier.

A closed trade's lesson is journaled before the post-mortem as `lesson_pending` under
`lesson:<event_id>` and is later marked `lesson_completed` or `lesson_skipped` (a storage failure
stays pending); `retry_pending_lessons()`
runs at analysis and reconciliation, verifies the durable post-mortem row by `trade_id`, and retries
storage with `experience_exists()` so an already stored trade is not counted twice or reflected
twice. A duplicate executor exit already in the ledger clears only the matching local position and
preserves a newer position opened meanwhile.

## Offline evaluation report

`scripts/evaluation_report.py`

`python scripts/evaluation_report.py [--root data] [--market <id-prefix|pair>] [--out report.md]
[--json-out report.json]` reads `data/markets/*/trading/brain_*/chroma.sqlite3` read-only and
builds an observational report from `trading_experiences` (`trade_*` and `update_*`) and
`semantic_rules`. It needs no LLM, changes no configuration or runtime data and activates nothing.
Sections cover overall and per-market performance plus entry quality (MFE/MAE in R), confidence
calibration, TP quality, policy/update groups, exit categories with MFE capture, repeated error
patterns, a `shadow_rule_id` hypothetical block and observational recommendations.

The only computable counterfactual is a `shadow_rule_id` block: the blocked result is 0 and the
unblocked result is the recorded PnL. Validation uses records entered after the rule's
`created_at`/`timestamp` and only `pnl_net_pct` with `pnl_costs_complete = True` (fewer than five
later trades is `insufficient_sample`; incomplete costs return `costs_incomplete` or
`costs_unverified`). A rule without `created_at`/`timestamp` yields `rule_metadata_missing` and a
recommendation to pause the decision (no autoactivation). Chroma stores booleans as 0/1 and the
report normalizes them. The report makes no claim about LLM or policy causality, has no post-exit
price path for other policy alternatives, and has no separate `target_quality` key — only
`tp_progress_at_peak` and `tp_reached_at_peak`. Records without `policy_version` are
counted from `pnl_pct` only.

## Claim validation

`src/analyzer/trend_validator.py`, `src/analyzer/pattern_quality_scorer.py`, `src/trading/rr_policy.py`

Model claims are cross-checked against computed indicators: reported trend strength is compared
with the actual ADX, and pattern quality is replaced by a deterministic scorer — the corrected
score is written both into the returned analysis and into the `confluence_factors` entry the
closed trade teaches the brain. A **TRADING COSTS** section — the round-trip fee line — sits next
to the closed-trade performance statistics. In the `default` and `current` profiles, new model entries require a matching `ev_scenarios`
forecast and positive expected value at executable levels after fees and slippage, in addition to
the stricter of the configured R/R floor and the brain's learned threshold. Paper trading on those profiles also
rejects entries against the leading DI in TRANSITIONAL (c) and requires the forecast to exceed
break-even by at least five percentage points. In `classic` and `minimal`, EV is diagnostic only: the forecast requirement, the margin and the transitional-DI filter are not enforced. The margin is an experimental paper filter, not
a calibrated probability. Gross and net reward/risk and round-trip cost relative to ATR are diagnostics.
A new entry that skips the nearest qualifying target without a valid exception becomes HOLD in `default`, `current` and `current+`; `classic` and `minimal` log the mismatch without blocking.
Boundary eligibility uses the unrounded distance, not the displayed ATR multiple. These checks
do not change open positions.

`scripts/ev_outcome_report.py` reads a cycles metrics file offline and resolves every recorded
LONG/SHORT scenario from `ev_diagnostics` against forward candles at 24h, 3d and 7d horizons, so
decisions that stayed HOLD are evaluated too. It reports per side the number of analyses,
scenarios, take-profit/stop-loss outcomes, horizon expiries and missing data, mean model `p_win`
against the TP rate and the Brier score over resolved scenarios only, with HOLD split by
`clears_threshold`. Outcomes are settled on closed 1-minute candles (`--settlement-timeframe`,
default `1m`, separate from the analysis `--timeframe`): only bars lying fully inside
`[ts, ts + horizon]` count, a partial boundary bar that touches a level makes the outcome
`missing_data`, and a gap before the first hit also gives `missing_data` while a gap after a hit
does not change it. A single bar touching both levels resolves as stop-loss. Candles come from
public Binance klines or a frozen `--candles` snapshot pinned with `as_of` that reproduces the
report byte for byte; bars not closed by `as_of` are dropped and snapshots without `as_of` are
refused. Scenarios within one analysis are correlated and the report makes no claim of
independent trials or account P&L.

`resolve_entry_rr_floor(config, thresholds)` in `rr_policy.py` is the single policy for that
floor; the brain can only raise it, never lower it.

## Decision regime and nearest-level diagnostics

`src/analyzer/prompts/template_manager.py`, `src/analyzer/formatters/level_ladder_formatter.py`, `src/analyzer/nearest_level_validator.py`

The Decision Protocol classifies a market with one exhaustive, first-match table over Choppiness, ADX (`ADX_STRONG` from the active thresholds) and the printed leading-DI gap. Cases the table does not resolve are `UNCLEAR`: that is not a trade signal and grants no take-profit exception; `BREAKOUT` and `REVERSAL` are setups, not regime rows. The price-level ladder marks the first qualifying row above and below live with a suffix, using the same helper as the post-response validator. Only retested support/resistance, classic and Fibonacci pivots, Donchian and window highs/lows qualify; moving averages, VWAP/TWAP, bands, SAR, Chandelier, Ichimoku and 1× ATR volatility-reference rows do not. A boundary-fade target is exempt from the nearest-row diagnostic only under the table's RANGING or TRANSITIONAL (b)/(c) rows, with valid Donchian bounds and live within 0.5 ATR of the entry boundary. The validator compares structured `ev_scenarios` and BUY/SELL take-profits, logs mismatches and records `nearest_level_check`; it never changes the decision or rewrites model prices.

## Strategy profiles

`src/trading/strategy_profile.py`, `src/config/markets.py`, `src/config/loader.py`, `src/analyzer/prompts/template_manager.py`, `src/analyzer/prompts/prompt_text.py`, `src/analyzer/analysis_result_processor.py`, `src/analyzer/nearest_level_validator.py`, `src/trading/trading_strategy.py`, `src/trading/position_management.py`, `src/trading/guards/transitional_di.py`

An optional `[general] strategy_profiles` column pairs row-by-row with `crypto_pairs`; an omitted value resolves to `default`. Each row binds `Config.STRATEGY_PROFILE`; prompt and execution both read the shared `StrategyProfilePolicy` from `src/trading/strategy_profile.py`. The rendered prompt carries no literal profile name; its JSON `prompt_metadata` carries `strategy_profile`. The profile is part of the row identity: `default` keeps the existing `market_id` hash and data directory, while a named profile appends its name to the hash and keeps its own directory under `data/markets/<market_id>/` — trade history, position, intents, metrics, brain and paper capital account. `classic`, `current`, `current+` and `minimal` are paper-only: startup and settings-desk saves refuse them with `[executor_api] enabled = true`, and `TradingStrategy` refuses live mode.

| Profile | Prompt policy | Entry EV | Nearest qualifying TP | Transitional DI | Mode |
|---|---|---|---|---|---|
| `default` | full current policy | gate can reject | mismatch becomes HOLD | paper block | paper/live |
| `current` | full current policy | gate can reject | mismatch becomes HOLD | paper block | paper only |
| `current+` | full current policy, independent paper copy of `current` | gate can reject | mismatch becomes HOLD | paper block | paper only |
| `classic` | v1.3-inspired ADX thresholds, confluence evidence and R/R rules | diagnostic only | logged, no HOLD | not applied | paper only |
| `minimal` | direction, invalidation, risk and costs; no regime table or confidence thresholds | diagnostic only | logged, no HOLD | not applied | paper only |

Common to every profile: the configured-symbol and max-position guards, shared-account portfolio limits, the stricter of the configured R/R floor and the brain's learned threshold, the ATR/1%/technical minimum-SL rejection, the 10% SL and 50% TP safety clamps, risk fees and slippage, and learned-rule filtering. `classic` and `minimal` compute and log EV as a diagnostic and never block on it; `ev_scenarios` is not required for entry there, and execution indicators still carry `p_be`, `margin_pp`, `gross_rr`, `net_rr` and `round_trip_cost_atr` when computable. The profiles do not change the decision JSON schema; the prompt metadata and market rows carry `strategy_profile`.

`scripts/gate_comparison.py` prints an offline Markdown report (no arguments) for the active `binance` BTC/USDC 4h paper markets of `classic` and `minimal`, each profile separately. It pairs every entry with its closing row through `StatisticsCalculator.scan_closed_trades` and uses the resulting `pnl_quote` net after recorded paper fees. For each filter — EV only, Transitional DI only, nearest qualifying TP only — it compares the same entries with no filter: a blocked entry contributes 0 instead of its net PnL, entries missing the required entry telemetry count as unknown and stay out of the net totals, and a zero evaluated count is shown as no data. EV reads `margin_pp` from `trade_history.indicators_json` against `EntryEVGate.PAPER_MIN_MARGIN_PP`; Transitional DI reads `transitional_di_inputs` (`choppiness`, `adx`, `plus_di`, `minus_di`, `adx_strong_threshold`) and runs `TransitionalDiGuard`; nearest TP blocks only a `nearest_level_check.mismatches` item with `origin="analysis"` and treats an explicit empty list as no block. Missing `transitional_di_inputs` or `nearest_level_check` is unknown.

Each profile has its own `TradingAccountService` keyed by profile + exchange + market type + sandbox and its own row state, so sibling profiles of the same pair and timeframe do not share capital, positions, intents, brain, prompts or per-row cycle cost metrics (`trading/metrics/cycles.jsonl`). The shared `CostStorage` (`data/trading/api_costs.json`) and the dashboard Model spend are session-global across all rows, profiles and providers. The dashboard exposes `strategy_profile` and the labelled market name (`PAIR TF @ EXCHANGE [profile]` for named profiles) in `/api/markets`, the WebSocket bootstrap and portfolio rows.

## RAG news engine

`src/rag/`

Free RSS feeds (CoinDesk, CoinTelegraph, Decrypt, CryptoSlate) parsed with `feedparser` and
`defusedxml`, enriched over plain HTTP with trafilatura text extraction, plus market
data from CoinGecko, DeFiLlama and Alternative.me. Relevance scoring runs locally; the news
block is capped by the prompt budget like every other section. The fetched `news_database` is
shared, but retrieval is per market: `AnalysisEngine` builds the query from the base coin's full
name and its 24h ticker change (`bitcoin price decline pullback`, `ethereum price range
consolidation`) and passes the row symbol to `RagEngine.retrieve_context`. `ArticleScoringPolicy`
weights query keywords (title 10, body 3, categories 5, tags 4), coin/symbol matches in the title,
body, categories and detected coins, category importance, density, 24h recency and source weight,
with a coin-presence multiplier (0.1 absent, 0.35 body-only, 1.0 in the title). Story duplicates
collapse within 2h; the top `RAG_NEWS_LIMIT` (5) candidates prefer full bodies and fit
`max_tokens` (5000). The Brain tab's News panel shows the pushed news snapshot preview (the same payload `/m/{id}/api/monitor/news` returns, cached per panel for 1h), not that per-pair ranking.

When `[jev]` is enabled, `JevNewsClassifier` labels new articles (relevant, event type, sentiment,
materiality, novelty) through the shared Jev client. Classification runs as a background task, so
startup and analysis do not wait for it. The labels are cached on the article, logged to
`<data_dir>/jev_news.jsonl`, and applied as a bounded multiplier in `ArticleScoringPolicy`:
relevant news and material event types rank higher, price commentary, rumor and noise rank lower.
Without a label the multiplier is 1.0; classification failures leave the deterministic ranking
unchanged.

Concurrent markets share one DeFiLlama refresh (stablecoins, chains, DEX volumes, fees, options).
Each parallel component has a 20-second fetch limit. On failure, a cached value keeps its original
timestamp and is eligible for up to six hours. The market overview labels stale data and its age.
Alternative.me caches and persists its seven-day Fear & Greed series for `update_interval_hours`,
so a 4-hour cycle does not refetch it within that window; the perpetual funding rate rides the
row's ccxt exchange client and falls back across the other supported exchanges, and once a position
is open the position monitor reads the public Binance trade stream rather than calling `fetch_ticker` every ten seconds.

## Shared paper capital

`src/trading/account.py`, `src/trading/statistics.py`, `src/composition/provisioners.py`

Markets on the same strategy profile, exchange, market type (spot/futures) and sandbox share one
paper capital account. The account starts with `demo_quote_capital` once, not once per pair. Its
current capital is that initial amount plus realized P&L from every closed trade in every market
of the group, including inactive markets still recorded in `data/markets/index.json`; a different
strategy profile, exchange, market type or sandbox starts a separate account with its own initial
capital. Trade histories, open positions, brains, prompts, exchange clients and providers stay
per market.

Sizing, guard evaluation, the prompt's **Capital Status** (total capital, allocated across every
open position in the group and available), EV inputs and portfolio P&L all read this one account.
A new entry larger than available capital is clamped to it; when nothing is available the entry
is rejected as HOLD. Each market's `statistics.json` stays its own trade ledger statistics, while
`TradingStatisticsService` reads and recalculates the shared account; `/api/performance/stats`,
`/history` and `/account` return the account-level statistics, equity curve and report (headline,
metrics, per-pair P&L, open positions, recent closed trades). Closing a trade invalidates the cached
global report and pushes the updated projection to every connected dashboard tab. The dashboard
portfolio merges every distinct capital account report once, while a market's trading view carries
only that market's account report.

## Live dashboard

`src/dashboard/server.py`, `src/dashboard/stream.py`, `src/dashboard/portfolio.py`, `src/dashboard/static/`

FastAPI + WebSocket SPA served on `127.0.0.1:8000` by the template (or the public instance at
[semanticsignal.qrak.org](https://semanticsignal.qrak.org)) with four tabs: **Trading**, **Brain**,
**Prompt & response** and **Console**. The browser does not fetch market data from the server: one
root WebSocket per tab pushes every portfolio, market and view payload, and the client only formats
and renders what it receives (the console keeps its own push socket; the settings desk keeps its HTTP
API).

One dashboard process serves every configured market row (`src/dashboard/market_panel.py`). A single
market keeps the original unprefixed HTTP routes (`/api/brain/*`, `/api/monitor/*`,
`/api/performance/*`, `/api/status/*`). With several markets each panel's HTTP routers live under
`/m/{market_id}`; unknown or malformed IDs are 404, and unprefixed market paths answer
`400 {"detail":"market required","markets":[…]}`. `/ws` is process-global in both modes. Each
market has its own `DashboardState`, caches and routers, so data never mixes; markets on the same
exchange, market type and sandbox share one paper capital account. `GET /api/markets` is public and
`no-store`: rows in configured order with `market_id`, pair, timeframe, exchange, provider,
`strategy_profile`, `label`, model, next check, current price, a safe position summary, analyses per
day and `path_prefix`. Settings and
`/api/console/live` stay unprefixed; the console stream is scoped by its validated `?market=<id>`
query.

### Push contract

`DashboardStream` (`stream.py`) serves `/ws?tab=trading|brain|model|console&market=<id>&frame=1h|4h|1d`
with the origin/host check and connection limits. On connect it pushes `bootstrap` (server clock,
selection, active configured market list, allowed tabs and frames), `portfolio`, `market` (position with lifecycle,
brain status, next check) and a `view` for the active tab; every message is
`{"type":…,"revision":n,"data":…}`. A client `select` switches tab, market or candlestick frame and
receives `selection` followed by fresh `market` and `view` payloads; a client `query` (`vectors` or
`post_mortems`) receives `query_result` only. Unknown selections answer `unavailable` and the client
shows a banner while keeping the last payloads.

The bot triggers pushes on a finished/failed analysis cycle, a closed position, a brain rebuild
lifecycle change, a news refresh, a changed next-check time and live trade prints (throttled to one
price-backed portfolio push per 0.9 s). Caches are invalidated before the payload is rebuilt; no
client timer polls the server. `DashboardState` delegates `publish_cycle()`,
`publish_trade_closed()`, `publish_brain_updated()`, `publish_news()`, `broadcast_price()`,
`update_next_check()` and `mark_brain_rebuild_*` to the attached stream, and `server.py` attaches it to
every panel state.

`PortfolioProjection` (`portfolio.py`) is the only place P&L is computed and merges every distinct
capital account report once for the global portfolio. Per open market it marks
`(price − entry) × size` for LONG or `(entry − price) × size` for SHORT and, for paper positions, takes
off the recorded entry fee and an estimated exit fee of `abs(size) × price × TRANSACTION_FEE_PERCENT`.
Totals add only priced positions; a quote older than 120 s is marked stale, and missing prices,
win rate/profit factor/drawdown without closed trades, or equity when any open position is unpriced
are `null`, never invented. `bootstrap` lists only the configured active markets for the picker;
the portfolio table keeps every account member, including inactive historical rows with their realized P&L.

The URL carries the selection (`?tab=…&market=…&frame=…`): tab clicks and market picks push state and
send `select`; Back/forward sends the stored selection. The client stores the last pushed payloads,
reconnects with the same selection and has no other data source. The sidebar countdown is the only recurring
client timer; it reads the selected market's `next_check_utc` from the pushed portfolio.

A shared **Market** selector bar sits above the tab content and keeps the current pair and timeframe
switchable on every tab, on phone and desktop. Changing it sends `select`; the active tab's view, the
Trading table, the prompt/response and the console market filter follow without reloading the page.

### Trading tab

The first tab merges overview and account statistics. Six KPI cards show unrealized P&L across every
open position (net of the estimated exit fee), equity (realized capital plus unrealized P&L), realized
P&L, open allocation, win rate and max drawdown. Below them the select-only **Markets** table lists
every row — pair, timeframe/exchange, side/size/allocation, entry, live price, unrealized P&L and
realized P&L — with the open markets first; inactive historical rows stay read-only, and clicking an
active row or choosing it in the **Market** selector above the tabs selects that market.

For the selected market the decision bar shows the brain action, confidence, trend and active rule
count, followed by the lifecycle strip from the pushed position payload. The **Price & trades** panel
draws the pushed candlesticks and fills with TradingView Lightweight Charts: frame buttons 1H/4H/1D
(30/90/365 days, defaulting to the market's configured timeframe), a window range, and the Measure,
Level, Clear, Grid and PNG tools. Entries are direction-coloured arrows, exits are P&L-coloured dots
snapped to their candles, volume is a histogram overlay and the crosshair legend lists that candle's
trades. The **Position** card shows entry/current price, net unrealized P&L, SL/TP execution mode,
the bot's SL/TP gauge, venue backstop, entry R:R and the execution-proof line; unverified evidence is
never filled in.

**Account performance** shows the account metric table (Sharpe, Sortino,
average/best/worst trade, session-wide model spend across all markets and providers) and the ten latest closed trades, then plots the shared
account's realized equity and underwater drawdown below as `BaselineSeries` charts with 7D/30D/90D/All windows. The server attaches
`return_pct` to each equity point and computes the drawdown series; the browser only draws and
formats them. Dates on the x axis use UTC; each legend follows the crosshair. On phones the KPI strip
becomes 2×3 (two columns), the price chart drops to 380 px and the tables become labelled cards
through `data-label`, with no sideways scroll.

### Brain, prompt and console

**Brain** collects everything the model saw or learned: the last decision and market context, Memory
(recalled closed trades ranked by current-condition match, five rows by default, sortable columns and
a "show all stored" view), Lessons (post-mortem cards with FTS search and an "show all" archive, five
newest in the prompt), Active rules (direction/regime/ADX bucket and a status chip when a rule is
excluded from the prompt), Blocked attempts and the **News** preview.
Show-all and search actions use the stream's `query` request. The tab opens light:
secondary data sits behind native `<details>`.

**Prompt & response** renders the last pushed prompt (system prompt and trading context as two
collapsible blocks, `## Raw OHLCV` folded to `<truncated>`) and the model reply without its JSON
block. The same prompt/response and news routes remain for direct callers, but the tab renders the
pushed model/brain views.

**Console** streams `/api/console/live?market={market_id}`: the log stream handler gives each
subscriber a bounded queue, redacts credentials and drops DEBUG; the console archive seeds the newest
seven days from `logs/Bot/`. The socket pushes `pages` on connect, a day `page` on request, lines,
idle pings and a new page list after the day rolls over; the market filter keeps that market's records
plus `[system]` and legacy untagged lines only in the single-market view. It reconnects and resets to
Live when the selection changes. Lines render timestamp, Rich-palette level colour, source, market
badge and message; the toolbar keeps level filter, Ctrl+F find highlighting, auto-scroll pause, Clear
and day buttons. There is no HTTP data route for the console.

The colour system lives in `static/css/base.css` as custom properties; a panel never hardcodes a
hue and headings are sentence case with uppercase reserved for 11 px labels. The dashboard keeps its
DOMPurify sanitizing for runtime text and the price chart's TradingView attribution link; other
charts disable their logo. Missing statistics render as `—`.

## Local settings desk

`src/dashboard/static/admin/`, `src/dashboard/routers/settings.py`, `src/config/settings_editor.py`,
`src/dashboard/docs.py`

`/admin/` is the operator's localhost desk. The **Settings** tab lists every key present in
the four `config/*.ini` files, with each file's comment block as help and loader-validated enums as selects; the
candidate set is checked with `Config(config_paths=...)` and written atomically, preserving comments,
order and line endings. The **API keys** tab shows only `set`/`source` for `keys.env` and never
returns a stored value. The **Documentation** tab renders the allowlisted Markdown pages with
`markdown-it-py` and sanitizes the HTML before it reaches the page. Reads and writes of the config
files require a loopback or trusted-network client (`[dashboard] trusted_networks`), a `Host` that is
local, in a trusted network or the machine name, and a same-origin `Origin`/`Referer`; the
documentation is public. No login,
session or hot reload: every save is `restart`-scoped. Full contract:
[SETTINGS_PANEL.md](SETTINGS_PANEL.md).

## Risk pipeline

`src/trading/guards/`, `src/managers/risk_manager.py`, `src/trading/rr_policy.py`

Pre-execution guard pipeline (configured symbol, position-size cap), shared-account portfolio
limits (daily loss, loss-streak cooldown, open positions, same-direction count and exposure), a
deterministic filter for learned `anti_pattern` rules and for `ai_mistake` rules matched by entry confidence plus a non-trending premise (`off`, `shadow`, `active`), an
entry R/R floor resolved by `rr_policy.py` (the stricter of `min_rr_entry` and the brain's learned
threshold) and dynamic SL/TP scaling. `min_rr_entry` defaults to `1.0`; the brain can raise it
after enough losing low-R/R trades. Soft exits at candle close, hard exits polled at a
configurable interval against the live ticker.

When the executor is live, the stop that actually runs is the bot's own check against the **real
market** (`reference_exit_check_seconds`, default 10 s); the exchange leg is a catastrophe
backstop at 2.5× the stop distance. Once price covers `sl_breakeven_progress` (default 0.5) of the
entry-to-TP distance the bot moves the stop to breakeven (the entry adjusted for entry/exit fees and
the configured slippage assumption) and never widens it back, whichever
decision the model sends. The floor is evaluated only during a successful analysis cycle, against the
ticker price fetched immediately before the decision, so an analysis that failed or a price that could
not be refreshed leaves the active stop alone. A worse proposal is clamped to the floor, and a stop
tighter than the floor still has to pass the tightening policy — if that policy rejects it, the floor
is applied anyway. `0` disables the automatic move but not the ban on widening a stop that already
sits at or beyond the entry. A forced move is not silent: the next prompt's
`### Last Action Outcome` says the bot, not the analysis, set the level, and the
decision history carries the same sentence.

`src/trading/stop_loss_tightening_policy.py`, `src/trading/position_time_decay_policy.py`,
`src/trading/post_exit_audit.py`, `src/trading/stop_quality.py`

The deterministic profit lock runs on every live-reference or paper hard-exit price check: 0.75R
moves the stop to breakeven after fees and slippage, then 1R protects 25% of peak unrealized
profit, 1.5R 40%, 2R 60% and 3R 70%. It only tightens; live executor UPDATEs are forwarded through
the position status monitor, while paper checks record the same bot override in history.
Counter-trend positions carry a time-decay clock in analysis candles: review at 3, stale after 6
with no new profit extreme for 3, justify at 9, and deterministic CLOSE at 12 unless the trend
flipped with ADX >= 25 and the stop already locks profit. Paper time-decay exits store `time_decay`
in history and post-mortem and are reported once through `PositionStatusMonitor.handle_position_closed()`
for any model signal (HOLD/BUY/SELL/CLOSE); the prompt's position context presents a force-close as
conditional on the trend-flip exception until the analysis verifies it. The prompt selects SL and TP
from structure, falling back to the active profile's ATR multiple when no structural SL level exists;
the Risk Manager applies the 10% SL and 50% TP safety clamps, and the R/R gate runs on the executable
levels. A new BUY/SELL entry requires an available ATR and an executable SL distance of at least
`max(1 × ATR, 1% of the signal price, max(2 × (fee + slippage) + spread, tick / price))`
(spread and tick from market microstructure when available); missing ATR or a smaller SL produces HOLD
before the EV gate, and the SL is never widened. This minimum does not apply to position management.
The Brain audits closed trades four closed candles after exit, records
`post_exit_mfe_r`/`post_exit_mae_r`/`post_exit_tp_reached`/`post_exit_wider_stop_tp`, completes the
audit only when all four consecutive expected candles exist (otherwise `insufficient_data` with no
metrics; a lesson retry preserves the audit), and synthesizes one scoped `stop_policy` rule per
`timeframe|direction|regime|volatility|ADX` context: unchanged-stop trades are bucketed by initial
SL width (<1.25 / 1.25-1.5 / >=1.5 ATR), needing at least 3 trades in two buckets and 6 total, with
Wilson 95% CIs and an `evidence_strength` label. TP evidence (post-exit MFE beyond the original TP)
needs its own five audited trades in that context and can appear without two SL buckets, without
recommending an optimal TP. Reflection refreshes changed rules periodically and when audits resolve,
deactivates rules whose context lacks current evidence (reactivating when evidence returns), and
measures freshness from `evidence_latest_at` rather than created_at or reflection time. Up to two
matching scoped `stop_policy` rules render in `### Learned Stop/TP Width Evidence`; global
stop-width rules are withheld and retired, and the section never overrides the model.

## Jev classification

`src/utils/jev_client.py`, `src/rag/jev_news_classifier.py`, `src/trading/jev_lesson_classifier.py`

One shared Jev 1.14 client, selected by `[jev]` provider (`commandcode`, `opencode` or
`openrouter`), supplies typed probabilities to two classifiers. News articles are classified for
relevance, event type, sentiment, materiality and novelty; the result is stored on the article
and folded into `ArticleScoringPolicy` as a bounded `jev_multiplier` (0.25–2.0). Post-mortem
results are classified for mistake type, process validity, lesson actionability and consistency;
the JSON is stored on the post-mortem row and rendered as a compact `[Jev: ...]` suffix in the
Brain lesson block; a one-line legend above the lessons explains the suffix fields. Jev receives the
initial and final stops, recorded adjustments and stop origin.
Brain shows `stop_too_tight` only when the model set the active stop. For automated stops or
records without a known origin, Brain marks the attribution as unconfirmed and keeps the lesson.
Every call appends to a JSONL journal (`<data_dir>/jev_news.jsonl` or
`<data_dir>/trading/jev_lessons.jsonl`). A missing key, timeout or malformed answer fails open:
the article stays unclassified and the post-mortem is stored without a Jev label. Neither
classifier changes a trade signal, entry size, stop or target.

## Provider routing and retries

`src/managers/provider_orchestrator.py`, `src/platforms/ai_providers/`, `src/utils/decorators.py`

One provider per market row serves every request: `[ai_providers] provider` is the global default and
`pair_providers` may name another per row from Google Gemini, DeepSeek, OpenRouter, OpenCode Go,
Command Code, Meta Model API, or `custom`. Every provider except Google runs on one
`OpenAICompatibleClient` (`OpenRouterClient` adds `extra_body.reasoning` and the generation-cost lookup;
`DeepSeekClient` overrides `_chat`/`_log_usage` and opts into `retry_on_empty`; OpenCode Go and Command Code also opt into the same `retry_on_empty` rejection-and-retry path); `custom` uses it too, or `AnthropicCompatibleClient` with `custom_protocol = anthropic`, so a
new OpenAI-style provider is a base URL plus a model in the config. OpenCode Go and Command Code are
flat subscriptions whose per-model monthly allowances are tracked as notional cost. Meta Model API
is pay-as-you-go with a flat rate table and no JSON mode, so it shares the narrative-plus-fenced-JSON
wire format with OpenCode Go and Command Code. There is no
fallback to another provider or model: a provider that does not answer is retried up to 5 times with a
growing wait whose last attempt lands about 15 minutes before the next candle; a cycle that still has
no answer logs the error and records `CycleState.FAILED` (`analysis_error`), never a fabricated HOLD.

## Read-only MCP server

`src/mcp_tools/history_server.py`, `requirements-mcp.txt` (optional)

An MCP server over the bot's own ledger and brain for agent clients. `recent` returns the newest
`trade_history` rows (timestamp, symbol, action, prices, size, fee), `stats` returns decision counts
per action for a window plus its coverage, and `similar_context` ranks the stored closed trades by
condition match against a condition document. All three open their databases with `mode=ro` and
`PRAGMA query_only`, so a write fails inside SQLite; there is no order, config or write tool; `recent` caps `limit` at 200 rows, `similar_context` caps it at 50, and `stats` has only the `days` window. The bot never imports it, so `pip install -r requirements-mcp.txt` is
needed only where a client runs. Tool contract and client JSON: [MCP.md](MCP.md).

## Regression tests

`tests/` — the collected count and the measured duration live in [`claims.json`](../claims.json).
The suite marks no test `integration`; CI's
`-m "not integration"` selects the full suite. The MCP server-construction test skips when `mcp`
is absent; `requirements-dev.txt` installs it for CI. The suite covers LLM output corruption,
async races, rate-limit backoff, closed-loop feedback and spot/futures wiring. Real temporary
SQLite and ChromaDB databases are exercised, without live model or exchange calls.

## Layered agent documentation

Root `AGENTS.md` holds the shared policy; scoped `AGENTS.md` files under `src/` hold what only
that part of the tree needs to know. A coding model reads one package instead of the
whole manual.

## Key files

| Path | Role |
|------|------|
| `start.py` | Entry point — 9-stage dependency provisioning, ChromaDB, CoinGecko cache |
| `src/app.py` | Main async loop, ticker fetch, analysis orchestration, unconfirmed-command alerts |
| `src/trading/brain.py` | `TradingBrainService` — context assembly, experience recording, reflection triggers |
| `src/trading/vector_memory.py` | ChromaDB interface — trade experiences, semantic rules, blocked trades, deterministic condition ranking |
| `src/trading/vector_memory_rules.py` | `VectorMemoryRulesMixin` — rule lifecycle: decay scoring, evidence ranking, surprise ratio |
| `scripts/brain_rule_audit.py` | Read-only audit of duplicate semantic rules and reflection recompute on an isolated brain copy |
| `scripts/evaluation_report.py` | Read-only observational report over experience stores: attribution, exits, confidence, shadow rules |
| `src/trading/executor_handler.py` | Forwards decisions to the executor over HTTP, JSON file fallback, dead-letter queue |
| `src/trading/executor_reconciliation.py` | Compares bot state with the executor's, resolves positions and late receipts |
| `src/analyzer/analysis_engine.py` | Market analysis orchestration — indicators, RAG, LLM call, dashboard chart |
| `src/trading/strategy_profile.py` | `StrategyProfilePolicy` — shared EV, nearest-TP, transitional-DI and paper-only switches per profile |
| `src/managers/provider_orchestrator.py` | Single-provider routing, prompt budget and response validation |
| `src/managers/risk_manager.py` | Dynamic SL/TP, position sizing, friction tracking |
| `src/managers/post_mortem_repository.py` | Stores model-written post-mortems with entry conditions; the brain includes up to five condition-ranked ones (90-day TTL); existing databases need `scripts/migrate_post_mortem_conditions.py` |
| `src/trading/trading_strategy.py` | Position lifecycle, guard enforcement, exit monitoring |
| `src/analyzer/prompts/template_manager.py` | System prompt construction with a falsification-based invalidation step |
| `src/analyzer/trend_validator.py` | Cross-checks model-reported trend strength against the computed ADX |
| `src/analyzer/pattern_quality_scorer.py` | Deterministic pattern quality scoring replacing the model's self-reported score |
| `src/notifiers/notifier.py` | Discord notifications with message-expiration tracking |
| `src/config/settings_editor.py` | `SettingsEditor` — comment-preserving INI/env edits, etag, loader validation, atomic writes |
| `src/dashboard/routers/settings.py` | `/api/settings/*` — loopback/trusted-network guard, config/keys reads and writes |
| `src/dashboard/docs.py` | `DocsLibrary` — allowlisted Markdown rendering and link/asset rewriting |
| `src/dashboard/static/admin/` | The `/admin/` page: Settings, API keys and Documentation |
