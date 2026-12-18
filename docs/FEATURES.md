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
- up to **5 recent post-mortem lessons**,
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
(`time,open,high,low,close,volume`, oldest first, UTC). The analysis and daily tables are capped at
**183 closed candles** — 30.5 days at 4h and 183 days at 1d, enough to cross-check the `30d` and
`180d` rows of `## Period Metrics` at those frames. The weekly table is capped at **104 closed candles
(two years)**. The separate daily table is included only for a sub-daily analysis frame.
Indicators still run on the full 999/365/300 candles; only the table is capped.

Why it is there: on 2026-11-22 an 8-cycle reading test asked the model for the last close, the
180-day high and low, the position inside that range and the 30-candle direction. With the numeric
prompt alone it scored **47%** of fields and **0/8** on the 180-day high; with the tables it scored
**92%** and **8/8**. That test measured whether the model can answer from data it was given, not
whether any decision rule needs it — no rule does, and a 13-cycle decision ablation found the tables
change the signal no more often than sending the same prompt twice. They are a hedge against
questions nobody precomputed, not a fix for a missing input.

The tables cost ~16.5k prompt tokens per cycle (~$0.0025 off-peak) and are the **first** section the
prompt budget drops when a request would not fit (`PromptBudgetPolicy.OPTIONAL_SECTIONS`).

Console and dashboard show the section as `<truncated>` (`truncate_ohlcv_section`): the model gets
every row, the human gets the rest of the prompt. `logs/Bot/<date>/Bot.log` keeps the full text.

## Long-term range in Period Metrics

`src/analyzer/market_metrics_calculator.py`

`## Period Metrics` carries a `180d` row built from the daily candles, not from the analysis frame:
999 4h candles cover only ~166 days, so a 4h slice could not honestly be labelled 180 days. The row
is labelled by its real coverage (`90d` on a token with 90 days of history) and is computed in
Python, so it survives the prompt budget dropping the raw tables. Every period row also carries
`RangePos:NN%` — where the last close sits between that period's low and high.

The header names the frame the shorter rows come from (`## Period Metrics (windows of 4h candles; the
180d row uses daily candles)`) and the rows are durations — `24h`, `2d`, `3d`, `7d`, `30d`, `180d` —
never `1D`. Before 2026-11-25 a second block, `## Market Data`'s "Multi-Timeframe Price Summary",
printed `4h/12h/24h/3d/7d` for three of the same windows with a change measured from one candle
earlier, so the model read two different percentages for `24h` and nothing explained the difference.
That block is gone; this table is the only period summary.

## Swing structure in the prompt

`src/analyzer/pattern_engine/indicator_patterns/structure_patterns.py`

With no picture in the prompt, "lower highs" has to arrive as text. The engine now reports a
`structure` category from swing pivots (a pivot is a bar that is the extreme of the ±5 bars around
it): `structure_uptrend` (higher high and higher low), `structure_downtrend` (lower high and lower
low), `structure_range` (the two disagree), `break_of_structure_bullish` / `_bearish` (the last close
beyond the most recent pivot) and `double_top` / `double_bottom` (two pivots within half a percent). Each line
carries the levels it compared, so the model can cite them.

Candlestick patterns were measured and **not** shipped. A replay over 8,108 BTC/USDC 4h candles
through the TA-Lib-defined detectors compares each pattern's forward 6/12/24-bar hit rate with the
unconditional base rate (one-sided binomial test, Bonferroni over 13 patterns × 3 horizons, threshold
p < 0.00128). No pattern passed: the best was `hanging_man` at 6 bars (p = 0.0102, edge +8.7 pp). The
detectors stay in the repository as the evidence, and nothing in the prompt claims a candlestick edge.

## Chart for humans, numbers for the model

`src/analyzer/pattern_engine/chart_generator.py`, `src/dashboard/static/modules/price_chart.js`

The bot renders a **1920×1080 PNG** candlestick chart with indicators for the Discord post. The model
never receives it: every request is text, carrying the computed indicator values (65 Numba-compiled
kernels live in `src/indicators`), the price action and the pattern list. The dashboard no longer
shows that PNG: its Overview draws the same idea interactively from `/api/performance/price`
(server-computed daily candles plus the bot's entries and exits, see below).

That is a measured decision, not a preference. On 2026-11-22 a 16-cycle, four-arm ablation replayed
the logged cycle prompts text-only twice and with the chart. The same prompt sent twice changed the
signal in 5 of 16 cycles; adding the chart changed it in 3 (old render) and 5 (current render), with
a smaller mean confidence gap than the repeat. A separate 8-point reading test showed the model does
read the image accurately (91% of fields, price to the cent), so the image was redundant rather than
unreadable: its "P1–P4" citations restated numbers already in the numeric block.

The render runs as its own `asyncio` task, started before the model call and awaited after it, so its
~12 s overlaps the analysis instead of delaying it. Export runs in a thread with a hard timeout and
**three attempts (two retries)**; a failed render keeps the previous Discord image and never affects
the cycle.

## Reflection engine

`src/trading/brain.py`, `src/trading/post_mortem.py`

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
keeping its counters, and is withheld from the prompt until it passes again. Rules with the old
binomial evidence are withheld until re-tested. The 5% bound covers one reflection family, not
every test the bot ever ran. At prompt build, candidates that fail the evidence gate or fall
outside their declared regime/ADX scope are withheld (not rendered as `scope mismatch`), and
`Brain recall:` logs the served, evidence-withheld and scope-suppressed counts separately.
`rules_served` counts lines that survive the 3-rule limit and the brain budget; if the request
budget later drops the rules section, the recorded served IDs are cleared. The dashboard exposes
`prompt_eligible` separately from `prompt_included`, the latter reflecting the IDs actually served
in the last prompt, with exclusions `evidence`, `scope`, `limit`, `budget` or `not_served`.

## Claim validation

`src/analyzer/trend_validator.py`, `src/analyzer/pattern_quality_scorer.py`, `src/trading/rr_policy.py`

Model claims are cross-checked against computed indicators: reported trend strength is compared
with the actual ADX, and pattern quality is replaced by a deterministic scorer — the corrected
score is written both into the returned analysis and into the `confluence_factors` entry the
closed trade teaches the brain. A **TRADING COSTS** section — current capital, realized P&L and
the round-trip fee — sits next to the closed-trade performance statistics; expected value is not a
prompt rule but is measured after the decision from `ev_scenarios` (`ev_diagnostics`), and the entry gate enforces the
stricter of the configured R/R floor and the brain's learned threshold.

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
`max_tokens` (5000). The dashboard News tab calls `/m/{id}/api/monitor/news`, which currently
returns the shared news snapshot preview cached per panel for 1h, not that per-pair ranking.

External calls are shared and cached. One DeFiLlama snapshot spends five requests (stablecoins,
chains, DEX volumes, fees, options) and both macro and DeFi fundamentals are read from it, behind one
`update_interval_hours` cache; the Alternative.me 7-day Fear & Greed history is cached for the same
window and persisted, so a 4-hour cycle does not refetch it; the perpetual funding rate rides the
bot's shared ccxt Binance client instead of a fresh one, and once a position is open the position
monitor reads the public Binance trade stream rather than calling `fetch_ticker` every ten seconds.

## Shared paper capital

`src/trading/account.py`, `src/trading/statistics.py`, `src/composition/provisioners.py`

Markets on the same exchange, market type (spot/futures) and sandbox share one paper capital
account. The account starts with `demo_quote_capital` once, not once per pair. Its current
capital is that initial amount plus realized P&L from every closed trade in every market of the
group, including inactive markets still recorded in `data/markets/index.json`; a different
exchange, market type or sandbox starts a separate account with its own initial capital. Trade
histories, open positions, brains, prompts, exchange clients and providers stay per market.

Sizing, guard evaluation, the prompt's **Capital Status** (total capital, allocated across every
open position in the group and available), EV inputs and portfolio P&L all read this one account.
A new entry larger than available capital is clamped to it; when nothing is available the entry
is rejected as HOLD. Each market's `statistics.json` stays its own trade ledger statistics, while
`TradingStatisticsService` reads and recalculates the shared account; `/api/performance/stats`,
`/history` and `/account` return the account-level statistics, equity curve and report (headline,
metrics, per-pair P&L, open positions, recent closed trades). Closing a trade refreshes peer
markets' account statistics pushes and history invalidation.

## Live dashboard

`src/dashboard/server.py`, `src/dashboard/static/`

FastAPI + WebSocket SPA served on `0.0.0.0:8000` (or the public instance at
[semanticsignal.qrak.org](https://semanticsignal.qrak.org)) with six tabs: Overview, Brain,
Prompt & response, Statistics, News and Console.

One dashboard process serves every configured market row (`src/dashboard/market_panel.py`). A single
market keeps the original unprefixed routes (`/api/brain/*`, `/api/monitor/*`, `/api/performance/*`,
`/api/status/*`, `/ws`). With several markets each market's brain, monitor, performance, WebSocket
and `DashboardPublisher` instances live under `/m/{market_id}/` (WebSocket `/m/{market_id}/ws`), with
its own `DashboardState`, cache and `ConnectionManager`, so data, pushes and caches never mix; an
unprefixed market path answers `400 {"detail":"market required","markets":[…]}` and an unknown ID is
404. `GET /api/markets` is public and `no-store`: it lists the rows in configured order with
`market_id`, pair, timeframe, exchange, provider, model, next check, current price, a safe position
summary (side, entry price, size), analyses per day and `path_prefix` (empty for one market,
`/m/{market_id}` for several). Settings and the `/api/console/live` route stay unprefixed; the
console stream is scoped by its validated `?market=<id>` query.

The market bar (`src/dashboard/static/modules/market_bar.js`, styles in `css/markets.css`)
reads `/api/markets` on start and is the only market selector. It sits inside the active
market-scoped tab just below its header (initially under Overview) as compact two-row buttons
(pair with timeframe · exchange · provider on top, next analysis and position below) with
`aria-current="true"` on the selected row. With several markets and no valid
`?market=` it rewrites the URL with `history.replaceState` to the first ID. A click pushes the new `?market=` with
`history.pushState` and dispatches `dashboard:market-changed`: the active tab, scroll position and
open menus stay in place while every panel resets its cache, charts reload their per-market levels,
the market WebSocket reconnects and late responses from the old market are ignored.
Back/forward (`popstate`) switches the same way. `market_context.js` validates the ID
(`^[0-9a-f]{64}$`) and exposes mutable `getMarketId()`/`getApiBase()` getters used by every
market-scoped fetch and WebSocket URL; `/api/markets`, `/api/console/live` and settings stay
unprefixed. A single market hides the bar. Several markets show it only on the market-scoped tabs
(Overview, Brain, Prompt & response, Console); Statistics and News show the shared account/news
view and hide the bar on `tab-activated` so there are no inert market buttons there.

The **Statistics** tab (`src/dashboard/static/modules/statistics_panel.js`) shows the shared
capital account of the current market panel (the same account for every pair on its exchange and
market type): six KPI tiles (capital, return, win rate, profit
factor, max drawdown, open allocation), an equity chart in dollars against the initial capital,
an underwater drawdown chart, a per-pair table with realized P&L and position, the account metric
table and the latest closed trades. `GET /api/performance/account` serves that report from
`TradingAccountService`; `/api/performance/stats` and `/history` return the account statistics and
equity curve on the same shared account. The tab fetches on activation, market change while active,
`dashboard:stats` and `dashboard:position` pushes, and when it returns to the foreground, never on
a timer; `dashboard:costs` updates the model-spend row. On phones the KPI strip becomes 3×2 (2×3 at
≤420 px) and the pairs and trades tables become labelled cards (`data-label`) with no sideways
scroll. Missing or non-finite statistics serialized as `null` (for example an infinite profit factor with no losing trades) render as `—` in both Overview and Statistics, never `0.00`.

The colour system is one place: every colour in `static/css/base.css` is a custom property
(`--accent-primary` for anything interactive, `--accent-success/-warning/-danger` for meaning,
neutrals for everything else). A panel never hardcodes a hue, and headings are sentence case; the
all-caps micro-label is reserved for values under 12 px.

Every log record carries a market tag from `MarketLogContext` (`[BTC/USDC 4h]`, `[ETH/USDT 1h]` or
`[system]`), prepended in the file, terminal and dashboard stream. The Console tab streams
`/api/console/live?market={market_id}`, which validates the panel ID and filters live records and
day pages to that market plus `[system]` (unknown IDs close with `1008`; legacy untagged archive
lines stay only in the unfiltered single-market view). On a market switch the console reconnects
and resets to Live without reloading. Each line renders timestamp, Rich-style level colour, source,
a coloured market badge and message spans; it keeps the all/error/warning/info level filter, find
bar (Ctrl+F, F3, Enter/Shift+Enter) highlighting matches across the spans, auto-scroll pause while
searching, and Clear (`src/dashboard/static/modules/console_panel.js`). Next to **Live** the toolbar
lists the last seven days read from `logs/Bot/` at startup; the server pushes the day list and lines
and re-sends the list when the day rolls over, the browser has no HTTP route to fetch them (only the
socket, one message per day click), DEBUG never appears, and credentials are masked before a line
reaches the stream or a day page. Prompt & response fetches `/m/{id}/api/monitor/last_prompt` and
`last_response` per selected market and uses matching Markdown heading/link/code/table/blockquote
colours from the dashboard tokens.

The page is push-driven: one WebSocket connection per tab carries an initial snapshot (status, position,
costs, statistics, decision, rules, countdown) and then only what changed — a light payload pushed by
`DashboardPublisher` when a cycle ends, a position closes, a brain rebuild finishes or a news refresh
lands, plus a throttled live price while a position is open. Heavy panels (candles, equity history,
news, vectors, post-mortems, prompt/response) are not polled either: the server announces the channel
that changed, the browser fetches it once, and only if that tab is open. Nothing refetches on a timer.
Each market panel owns its publisher and connection manager, so a broadcast on one market reaches
only the tabs connected to that market, except a closed trade on a shared capital account: its
peer markets' panels push the updated account statistics and invalidate history too.

The Overview opens with a six-number strip (return, capital, win rate, profit factor, max drawdown,
trades; each definition in its tooltip) and a one-line decision summary (action, confidence, trend,
active rules, model spend). It also carries a **lifecycle strip** fed by `GET /api/status/state`: the current analysis
cycle (including `skipped` with its reason), the derived position phase (`flat`, `entering`,
`closing`, `divergence`, `open_verified`/`open_reported`/`open_paper`/`open_unverified`) and the execution proof.
The position card shows the proof line and a notice while an entry or a close is unproven. Labels
and severity come from the API, so the UI and the trading prompt use the same vocabulary;
`docs/STATE_MACHINES.md` maps the evidence hierarchy.

The Brain tab shows a summary of decision inputs and the bot's learning history. **Last decision** is a verdict line (signal, confidence,
trend, position) plus the market context the model saw (classifier chips and ADX/RSI) from
`GET /api/brain/decision-summary`. **Memory** lists the closed trades the bot remembers, ranked by
how many entry conditions match the market the last decision saw; five rows by default, every
visible column sorts that set (the Match header included, by current-condition match), and a button
opens the whole store with sortable columns and expandable stored context. Context chips name their
source (Trend, MACD, RSI, volatility, sentiment) so opposing indicator readings are not merged into
one signal, and the win-rate breakdown by confidence, ADX, sentiment and volatility sits behind one
disclosure. **Lessons** is
the post-mortem archive from
`GET /api/brain/post-mortems` — one card per closed trade (verdict, symbol, P&L, close reason, the
lesson and a full-analysis disclosure) with an FTS5 search box; the newest five are the ones the
prompt carries. Below it sit **Active rules** (the learned rule cards from the pushed `/api/brain/rules` payload, each
with the direction, regime and ADX bucket it was learned in, and a status chip when the rule does
not reach the prompt: `brak potwierdzenia statystycznego — nie trafia do promptu` or
`poza zakresem — nie trafia do promptu`) and **Blocked attempts** (guard, direction, R:R, when). The
dashboard has per-client rate limits and a loopback-only trust rule for `CF-Connecting-IP`.

The Overview opens with **Price & trades** for the selected market's pair and exchange
(`GET /api/performance/price?timeframe=1h|4h|1d`) drawn with TradingView Lightweight Charts: price
axis on the right, volume bars in the bottom fifth, drag/pinch to scroll and zoom. The candle frame
switches between **1H** (30 days), **4H** (90 days) and **1D** (365 days) and opens on the analysis
frame the API returns for that market (its bound `Config.TIMEFRAME`, 1D when not offered); each frame has its own window buttons (4H: 1W / 1M / All, 1D:
3M / 6M / 1Y), the narrower one on phones, so a candle stays several pixels wide. The server keeps
each frame for one analysis interval and is dropped when the bot publishes a finished cycle, so the
chart picks up the new candle right after every analysis and after a restart. Hovering a marker
shows the time, side, price, signal or result of that trade. A small toolbar sits in the panel
header: **Measure** draws a rectangle over a drag and prints the change in percent, both prices, the
date range and the bar count; **Level** drops a dashed price level where you click and keeps it in
the browser until **Clear**; **Grid** toggles the horizontal grid and **PNG** downloads the chart as
an image with a solid background. While Measure or Level is on, dragging no longer pans the chart.
The bot's own fills sit on the candles: an entry is an arrow (up, below a long; down, above a short)
and an exit a dot coloured by its P&L (green up, red down, grey flat), each snapped to the candle it
falls in. Candles come from the row's configured exchange (`ExchangeManager.find_symbol_on`), never
from a different venue that happens to list the pair. The OHLCV legend above the chart follows the
crosshair and lists the trades on that candle.

The **Performance** panel plots the gain since the first recorded point **in percent**: a $10k
account swinging ±half a percent is invisible on a currency axis, so the same curve read as dollars
looked flat while exaggerating itself on an auto-scaled Y axis. It is drawn with the same library as
the price chart, as a baseline series around 0% (green above, red below); the legend above it
follows the crosshair with the date, the gain and the capital. Entries and exits live on the price
chart, so the equity curve stays one clean line, with a **7D / 30D / All** window.
The equity curve only re-renders a series when the pushed history actually changed, so a chosen range
survives a closed trade. **Prompt & response** shows the last prompt and the model's reply one above the other:
the prompt is the whole request in two collapsible blocks (the system prompt closed by default, the trading
context open), each summarised with its character count, with the `## Raw OHLCV` rows folded into
`<truncated>`; the reply is the narrative without its JSON block.
**Statistics** holds the shared account's equity and drawdown charts, per-pair and account tables
and recent closed trades. On phones (≤768 px) the KPI strip is 3×2 (2×3 at ≤420 px), the price
chart drops to 380 px, the experience table renders as one card per row with labelled fields
instead of a sideways scroll, the statistics tables become labelled cards, and the console keeps
its day buttons on a single scrolling strip with 36 px tap targets.

## Local settings desk

`src/dashboard/static/admin/`, `src/dashboard/routers/settings.py`, `src/config/settings_editor.py`,
`src/dashboard/docs.py`

`/admin/` is the operator's localhost desk. The **Settings** tab lists every key present in
the four `config/*.ini` files, with each file's comment block as help and loader-validated enums as selects; the
candidate set is checked with `Config(config_paths=...)` and written atomically, preserving comments,
order and line endings. The **API keys** tab shows only `set`/`source` for `keys.env` and never
returns a stored value. The **Documentation** tab renders the allowlisted Markdown pages with
`markdown-it-py` and sanitizes the HTML before it reaches the page. Reads and writes of the config
files require a loopback or WireGuard (`10.0.0.0/24`) client, a `Host` that is local, in that network
or the machine name, and a same-origin `Origin`/`Referer`; the documentation is public. No login,
session or hot reload: every save is `restart`-scoped. Full contract:
[SETTINGS_PANEL.md](SETTINGS_PANEL.md).

## Risk pipeline

`src/trading/guards/`, `src/managers/risk_manager.py`, `src/trading/rr_policy.py`

Pre-execution guard pipeline (configured symbol, position-size cap), an entry R/R floor resolved
by `rr_policy.py` (the stricter of `min_rr_entry` and the brain's learned threshold) and dynamic
SL/TP scaling. `min_rr_entry = 0.0` starts without a fixed R/R floor; the brain can raise it
after enough losing low-R/R trades. Soft exits at candle close, hard exits polled at a
configurable interval against the live ticker.

When the executor is live, the stop that actually runs is the bot's own check against the **real
market** (`reference_exit_check_seconds`, default 10 s); the exchange leg is a catastrophe
backstop at 2.5× the stop distance. Once price covers `sl_breakeven_progress` (default 0.5) of the
entry-to-TP distance the bot moves the stop to the entry itself and never widens it back, whichever
decision the model sends. The floor is evaluated only during a successful analysis cycle, against the
ticker price fetched immediately before the decision, so an analysis that failed or a price that could
not be refreshed leaves the active stop alone. A worse proposal is clamped to the floor, and a stop
tighter than the floor still has to pass the tightening policy — if that policy rejects it, the floor
is applied anyway. `0` disables the automatic move but not the ban on widening a stop that already
sits at or beyond the entry. A forced move is not silent: the next prompt's
`### Last Action Outcome` says the bot, not the analysis, set the level, and the
decision history carries the same sentence.

## Decisions gate

`src/analyzer/decision_gate.py`, `scripts/decision_gate_report.py`

A second, independent model scores the decision after the Python validators and before the response
is rendered: a `score` for the entry location, a `choice` for the next three candles and a `noul`
expectancy bit. In `size` mode, quality sets the entry-size multiplier — 0–1 halves the size,
2 takes three quarters, 3 leaves it alone — and a disagreeing direction multiplies it by 0.75 again,
with an overall floor of 0.5. The expectancy bit is recorded, not used for sizing. `shadow` calls
and journals the gate without changing the decision fields. The gate does not veto an entry;
downstream execution checks still apply.

## Provider routing and retries

`src/managers/provider_orchestrator.py`, `src/platforms/ai_providers/`, `src/utils/decorators.py`

One provider serves every request, chosen by `provider`: Google Gemini, DeepSeek, OpenRouter,
OpenCode Go, Command Code, Meta Model API, or `custom`. Every provider except Google runs on one
`OpenAICompatibleClient` (OpenRouter and DeepSeek subclass it for their cost lookup and JSON-mode
retry); `custom` uses it too, or `AnthropicCompatibleClient` with `custom_protocol = anthropic`, so a
new OpenAI-style provider is a base URL plus a model in the config. OpenCode Go and Command Code are
flat subscriptions whose per-model monthly allowances are tracked as notional cost. Meta Model API
is pay-as-you-go with a flat rate table and no JSON mode, so it shares the narrative-plus-fenced-JSON
wire format with OpenCode Go and Command Code. There is no
fallback to another provider or model: a provider that does not answer is retried 5 times with a
growing wait whose last attempt lands about 15 minutes before the next candle, and a cycle that still
has no answer becomes HOLD rather than an exception.

## Read-only MCP server

`src/mcp_tools/history_server.py`, `requirements-mcp.txt` (optional)

An MCP server over the bot's own ledger and brain for agent clients. `recent` returns the newest
`trade_history` rows (timestamp, symbol, action, prices, size, fee), `stats` returns decision counts
per action for a window plus its coverage, and `similar_context` ranks the stored closed trades by
condition match against a condition document. All three open their databases with `mode=ro` and
`PRAGMA query_only`, so a write fails inside SQLite; there is no order, config or write tool, and
`limit` is capped at 200 rows. The bot never imports it, so `pip install -r requirements-mcp.txt` is
needed only where a client runs. Tool contract and client JSON: [MCP.md](MCP.md).

## Regression tests

`tests/` — the collected count and the measured duration live in [`claims.json`](../claims.json),
so this page never repeats them. No test in this tree carries the `integration` marker, so the CI
command's `-m "not integration"` filters nothing; the MCP server-construction test skips if `mcp`
is absent, but `requirements-dev.txt` installs it for CI. The suite covers LLM output corruption,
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
| `src/trading/executor_handler.py` | Forwards decisions to the executor over HTTP, JSON file fallback, dead-letter queue |
| `src/trading/executor_reconciliation.py` | Compares bot state with the executor's, resolves positions and late receipts |
| `src/analyzer/analysis_engine.py` | Market analysis orchestration — indicators, RAG, LLM call, dashboard chart |
| `src/managers/provider_orchestrator.py` | Single-provider routing, prompt budget and response validation |
| `src/managers/risk_manager.py` | Dynamic SL/TP, position sizing, friction tracking |
| `src/managers/post_mortem_repository.py` | Stores model-written post-mortems; the brain includes up to five recent ones |
| `src/trading/trading_strategy.py` | Position lifecycle, guard enforcement, exit monitoring |
| `src/analyzer/prompts/template_manager.py` | System prompt construction with a falsification-based invalidation step |
| `src/analyzer/trend_validator.py` | Cross-checks model-reported trend strength against the computed ADX |
| `src/analyzer/pattern_quality_scorer.py` | Deterministic pattern quality scoring replacing the model's self-reported score |
| `src/notifiers/notifier.py` | Discord notifications with message-expiration tracking |
| `src/config/settings_editor.py` | `SettingsEditor` — comment-preserving INI/env edits, etag, loader validation, atomic writes |
| `src/dashboard/routers/settings.py` | `/api/settings/*` — loopback/WireGuard guard, config/keys reads and writes |
| `src/dashboard/docs.py` | `DocsLibrary` — allowlisted Markdown rendering and link/asset rewriting |
| `src/dashboard/static/admin/` | The `/admin/` page: Settings, API keys and Documentation |
