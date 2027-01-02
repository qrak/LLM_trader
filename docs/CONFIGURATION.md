# Configuration

Runtime configuration lives in four gitignored files under `config/`; the tracked templates are
the matching `*.ini.example` files. The loader in `src/config/loader.py` is the single source of
truth for key names and validation — if this page and the loader disagree, the loader wins.

## Files

| File | Sections |
|------|----------|
| `config/trading.ini` | `[general]`, `[risk_management]`, `[executor_api]`, `[demo_trading]`, `[exchanges]`, `[jev]` |
| `config/models.ini` | `[ai_providers]`, `[model_config]`, `[prompt_budget]`, `[model_context_windows]` |
| `config/research.ini` | `[rag]`, `[research_team]` |
| `config/app.ini` | `[dashboard]`, `[directories]`, `[debug]`, `[cooldowns]` |

Each section lives in exactly one file; a section repeated in two files aborts startup naming both.
To copy the templates:

```bash
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done
```

Edits take effect on the next start of the process: **Restart bot** in the settings desk or `Shift+R`
in the bot console both relaunch it in place. `Config` is read once at import and services bind their
frame/provider/dependencies during provisioning, so every key is `restart`-scoped. The local settings
desk at `http://localhost:8000/admin/` edits these keys through a form, uses the comments in the local
INI as field help, and validates the candidate with this loader before an atomic write; it is
reachable from the machine and from any CIDR added to `[dashboard] trusted_networks` when
`[dashboard] host` binds a non-loopback interface (the shipped template uses `127.0.0.1`, `0.0.0.0`
exposes it to the network) and never promises hot reload. Hand-editing the file remains supported. See
[SETTINGS_PANEL.md](SETTINGS_PANEL.md).

`[debug] logger_debug = true` records DEBUG messages and source locations in the local log
files after restart. Filter the daily `Bot.log` for `[DEBUG]` to see timings, prompt-budget
estimates and response validation without reading full model dumps. The terminal and dashboard
log stream stay at INFO and above. Set the flag to `false` and restart to stop recording DEBUG.

## Core settings

| Setting | Default | Description |
|---------|---------|-------------|
| `crypto_pairs` | required | Comma-separated markets, one per row (`BTC/USDC, ETH/USDC`). Lists in `[general]` pair **by index**, never as a cross product: row 1 is the first pair with the first timeframe, exchange, provider and strategy profile. Every row is an independent analysis with its own prompt, position, trade history, brain store and per-row cycle cost metrics under `data/markets/<market_id>/`; the shared `CostStorage` and dashboard Model spend cover the whole session across all rows and providers; rows with the same strategy profile, exchange, market type and sandbox share one paper capital account (see `demo_quote_capital`). Several rows run in paper mode only: `[executor_api] enabled = true` with more than one row aborts startup and every settings-desk save, and so does an explicit `[executor_api] intent_journal_path`, which every row would share (each row keeps `data/markets/<market_id>/trading/bot_position_intents.jsonl`). `ConfiguredSymbolGuard` rejects a decision that names another pair than its row. |
| `timeframes` | required | Analysis candle timeframe per row, same length as `crypto_pairs` (`4h, 1h`). Startup aborts naming the key when it is missing. Exit check intervals are validated against every row's frame. The prompt's trend labels and the brain's decay/freshness/reflection windows derive from the row's frame. Without a saved analysis, the first scheduled check waits for candle close plus two seconds. Manual requests can interrupt this wait. |
| `pair_exchanges` | absent = `auto` for every row | Optional. ccxt id from `[exchanges] supported` per row, or `auto`. Several rows may share one exchange. `auto` picks the first supported exchange that lists the pair and pins it in `data/markets/index.json`; a pinned exchange never changes on restart or outage. When present, the list has exactly as many entries as `crypto_pairs`. |
| `pair_providers` | absent = `default` for every row | Optional. `[ai_providers]` provider name per row, or `default` (= `[ai_providers] provider`). Several rows may share one provider and call it concurrently; the model and its keys come from that provider's settings, and only providers a row uses need their API key. When present, the list has exactly as many entries as `crypto_pairs`. |
| `strategy_profiles` | absent = `default` for every row | Optional. Strategy profile per row: `default`, `classic`, `current`, `minimal+` or `minimal` (values are normalized to lowercase). When present, the list has exactly as many entries as `crypto_pairs`. `default` keeps the current policy and its existing `market_id`; `classic`, `current`, `minimal+` and `minimal` are paper-only (startup and every settings-desk save refuse them with `[executor_api] enabled = true`) and each keeps its own state, capital account and `market_id`. What each profile changes: [FEATURES.md](FEATURES.md#strategy-profiles). |
| `market_type` | `spot` | `spot` or `futures`. The prompt uses BUY/SELL for `spot` and LONG/SHORT for `futures`; ccxt receives `spot` or `swap` accordingly. Any other value aborts startup. |

`market_id` is the SHA-256 of `[exchange, pair, timeframe, market_type, sandbox]` for the `default` profile; a named profile appends its name as a sixth element. The provider and the row position are not part of it, so reordering rows or switching a row's provider keeps its history, and `default` keeps the id and data directory it had. One exchange + pair + timeframe may run once per strategy profile, so the same market can run under `default` and a named profile side by side, each with its own state under `data/markets/<market_id>/`.

| `model_verbosity` | full | New-analysis detail: low (~300), medium (~800), high (~1500), full (~4000 narrative output tokens) |
| `provider` | `googleai` | The one AI provider (`googleai`, `openrouter`, `deepseek`, `opencode`, `commandcode`, `meta`, `custom`). There is no fallback to another provider or model. |
| `custom_headers` | `{}` | Extra HTTP headers for the `custom` provider only (OpenAI and Anthropic protocol), as a one-line JSON object: `{"CommandCode-Session-Id": "llm-trader-bot"}`. Header names must be valid HTTP tokens; values are 1–4096 printable ASCII characters. Never put API keys here — they appear in the settings desk like other config values; use `CUSTOM_API_KEY`. |
| `demo_quote_capital` | 10000 | Initial simulated capital (USDC) for each capital account: one account per strategy profile + exchange + market type (spot/futures) + sandbox. All rows with the same strategy profile, exchange and market type share it (current capital = initial + realized P&L across their closed trades, including inactive markets in `index.json`); a different strategy profile, exchange or market type starts its own account |
| `max_position_size` | 0.10 | Hard ceiling for a position as a fraction of capital; a regime profile may only tighten it, and the prompt renders the resulting effective caps |
| `min_rr_entry` | 1.0 | Baseline R/R floor for the entry gate (`0` disables the fixed floor; the brain can raise it) |
| `max_daily_loss_pct` | 0.02 | Block new entries when the shared account's realized loss for the current UTC day reaches this fraction of current capital (`0` disables) |
| `max_portfolio_exposure_pct` | 0.25 | Block a new entry when open allocations plus the planned entry exceed this fraction of the shared account's current capital (`0` disables) |
| `max_open_positions` | 3 | Non-negative integer: maximum open positions across every market on the shared account; further entries are blocked (`0` disables). Fractional, negative or non-numeric values fail startup and settings-desk saves, never rounded |
| `max_same_direction_positions` | 2 | Non-negative integer: maximum open positions in the same direction across the shared account; further entries in that direction are blocked (`0` disables). Fractional, negative or non-numeric values fail startup and settings-desk saves, never rounded |
| `loss_streak_limit` | 3 | Non-negative integer: number of consecutive closed losses across the shared account that starts an entry cooldown (`0` disables). Fractional, negative or non-numeric values fail startup and settings-desk saves, never rounded |
| `loss_streak_cooldown_hours` | 4 | Hours during which new entries are blocked after the loss-streak limit is reached (`0` disables the cooldown) |
| `learned_rule_enforcement` | `shadow` | Enforcement of learned rules: `anti_pattern` rules must match declared direction and scope; `ai_mistake` rules match stored `entry_confidence` plus the non-trending premise (declared scope, when present, must also match): `off`, `shadow` (log only) or `active` (reject the entry) |
| `stop_loss_type` | `soft` | `hard` (interval polling) or `soft` (candle close). The template uses `hard` |
| `stop_loss_check_interval` | configured timeframe (template: 1m) | Hard-exit polling interval, `s`/`m`/`h`/`d`/`w` (`30s`, `1m`); must not exceed the timeframe, the shortest is `5s` |
| `take_profit_check_interval` | configured timeframe (template: 1m) | Same as `stop_loss_check_interval`, for the take-profit leg |
| `stop_loss_confirm_seconds` | 0 | Anti-wick guard for hard stops: require consecutive valid observations beyond the stop spanning this many seconds (`0` = first breach). A missing or invalid quote, a gap of at least two polling intervals, or a changed level resets confirmation. Polling does not prove what happened between samples |
| `take_profit_confirm_seconds` | 0 | Same as `stop_loss_confirm_seconds`, for the take-profit level |
| `reconcile_interval_seconds` | 120 | How often (seconds) the executor position status is reconciled with the local position while the executor is live. Positive finite number; `0`, negative or non-numeric values abort startup |
| `stream_price_max_age_seconds` | 15 | Maximum age (seconds) of a trade-stream print before the bot treats it as stale and falls back to the ticker. Positive finite number |
| `reference_price_max_age_seconds` | 60 | Maximum age (seconds) of a real-market reference price used for the live exit check. Positive finite number |
| `enabled` (`[executor_api]`) | `false` | `false` = **paper mode**: no orders leave the bot; entries and SL/TP/CLOSE exits are simulated at the observed market price moved adversely by `slippage_percent`, charged `transaction_fee_percent` and booked into history, statistics and the Brain. `true` forwards orders; a row whose strategy profile is `classic`, `current`, `minimal+` or `minimal` refuses `true` at startup and on settings-desk saves |
| `sl_breakeven_progress` | 0.5 | Fraction of the entry-to-TP distance required to move the SL to breakeven; the price must also be at least one entry buffer away. The breakeven level is the entry adjusted for the entry fee, the estimated exit fee and `slippage_percent` (never below cost for the side). The bot does not widen the stop back (`0` disables that automatic move). It is evaluated only during a successful analysis cycle and only against a freshly fetched ticker price, and the bot applies it whichever decision the model sends: a worse proposal is clamped to the floor, a proposal the tightening policy rejects still leaves the floor in force. `0` does not permit widening a stop that already sits at or beyond the entry |
| `sl_profit_lock_enabled` | true | Deterministic profit lock monitored on every live-reference or paper hard-exit price check. It protects peak unrealized profit in initial-risk multiples: 0.75R moves the stop to breakeven after fees and slippage, 1R protects 25% of peak profit, 1.5R protects 40%, 2R protects 60%, and 3R protects 70%. The stop only tightens and a live executor UPDATE is forwarded on each change. When false only the model/analysis-cycle floors remain active |

The prompt chooses TP from market structure: boundary mean-reversion uses the opposite Donchian boundary; other entries use the nearest qualifying ladder row, with the trend-waypoint exception; no qualifying row rejects the side. The Risk Manager applies distance limits: SL distance <= 10% of entry and TP distance <= 50% of entry. A farther SL is clamped to entry × 0.90 for LONG / × 1.10 for SHORT, and a farther TP to entry × 1.50 for LONG / × 0.50 for SHORT; the clamp is recorded as `sl_distance_max`/`tp_distance_max` friction and sets `sl_source`/`tp_source` to `policy`. A new BUY/SELL entry requires available ATR and an executable SL distance of at least `max(1 × ATR, 1% of the signal price, max(2 × (fee + slippage) + spread, tick / price))` (spread and tick from market microstructure when available); missing ATR or a smaller SL is HOLD before the EV gate, never widened. This minimum does not apply to position management. R/R is checked on the executable levels. A missing SL or TP uses the active profile ATR fallback when ATR is available: aggressive 1.5× SL / 3× TP, neutral 2× SL / 4× TP, conservative 2.5× SL / 5× TP, followed by the same distance clamp.
| `slippage_percent` (`[demo_trading]`) | 0.0005 | Per-side slippage assumption (fraction, `0.0005` = 5 bps). Paper entries and exits fill at the market price moved adversely by this fraction; the same rate is the exit slippage allowance in the breakeven floor |
| `reference_exit_check_seconds` | 10 | How often the SL/TP is checked against the REAL market while a position is open and the executor is live (`0` = off). This is the stop that runs; the exchange leg is only a catastrophe backstop |
| `market_overview_max_age_hours` | 24 | Age (hours) at which the periodic RAG task rebuilds the market overview |
| `market_overview_read_max_age_hours` | 1 | Age (hours) at which a prompt read refreshes the market overview itself instead of serving the cached one |
| `news_retention_hours` | 24 | Hours a news article stays in the news database. Positive number |
| `news_fetch_max_age_hours` | 72 | Maximum age (hours) of a fetched article before it is dropped. Positive number |
| `market_overview_quote` | `USDT` | Non-empty uppercase quote currency used for the market-overview pairs |
| `coingecko_api_base_url` | `https://api.coingecko.com/api/v3` | CoinGecko API root; must be an https URL without credentials |
| `defillama_base_url` | `https://api.llama.fi` | DeFiLlama API root; must be an https URL without credentials |
| `defillama_stablecoins_url` | `https://stablecoins.llama.fi` | DeFiLlama stablecoins API root; must be an https URL without credentials |
| `defillama_fetch_timeout_seconds` | 20 | Per-request timeout (seconds) for DeFiLlama calls. Positive number |
| `defillama_max_stale_hours` | 6 | Age (hours) at which a cached DeFiLlama snapshot is discarded as stale. Positive number |
| `alternative_me_base_url` | `https://api.alternative.me` | Alternative.me API root; must be an https URL without credentials |
| `alternative_me_update_interval_hours` | 12 | Hours between Alternative.me Fear & Greed refreshes. Positive number |
| `story_url` | `https://qrak.org/story/` | Public story link shown by the dashboard; empty disables the link, non-empty must be an https URL |
| `console_retention_days` | 7 | Number of daily console pages the dashboard keeps. Positive integer |
| `console_lines_per_day` | 10000 | Maximum console lines kept per day. Positive integer |

CoinGecko source freshness is separate from overview build age. On rebuild, a source snapshot older than six hours triggers a refetch that bypasses the HTTP cache. If fresh data is unavailable, the prompt labels an older snapshot with a known source timestamp as historical, not current.

## Strategy profiles

`[general] strategy_profiles` is optional and pairs by index with `crypto_pairs`, like the other market columns. Omitted rows use `default`. Three paper rows of one market on the default `[ai_providers]` provider:

```ini
[general]
crypto_pairs = BTC/USDC, BTC/USDC, BTC/USDC
timeframes = 4h, 4h, 4h
pair_exchanges = binance, binance, binance
pair_providers = default, default, default
strategy_profiles = classic, current, minimal+, minimal
```

`classic`, `current`, `minimal+` and `minimal` are paper-only and get their own state and paper capital account; `default` keeps the current policy and is the only profile allowed with `[executor_api] enabled = true`. `minimal+` is an independent paper copy of `current`. Profile behavior and prompt differences: [FEATURES.md](FEATURES.md#strategy-profiles).

## Sampling per provider

`temperature`, `top_p` and `top_k` reach the wire only from the provider-prefixed keys in
`[model_config]`: `deepseek_temperature`/`_top_p`/`_top_k`, `opencode_*` and `commandcode_*`.
Meta has no sampling keys at all: its branch sends only `meta_max_tokens` and
`meta_reasoning_effort`, and `top_k` must never be added there because Meta rejects it and the
shared retry cannot strip a key moved into `extra_body`. An
empty key means the provider's own default for that model — the parameter is not sent at all, and
the settings panel badges the row `provider default` while the field is empty. The unprefixed
`temperature`/`top_p`/`top_k` above belong to the fallback model branch (`openrouter`); a provider
branch never reads them.

`top_k` has no keyword in the OpenAI SDK, so `OpenAICompatibleClient._split_config` moves it into
`extra_body`. A provider that rejects it there is not retried without it — the parameter retry only
strips keys it passed to `create()` — unlike a rejected `temperature`/`top_p`, which it drops by
name. The opencode model advertises all three as supported for `deepseek-v4.1-flash`; the values are not
validated by the bot, the provider enforces its own ranges.

## Custom endpoint and retries

`provider = custom` talks to any OpenAI- or Anthropic-compatible server: `custom_protocol = openai`
posts to `{custom_base_url}/chat/completions`, `anthropic` posts to `{custom_base_url}/messages`
(so an Anthropic base URL ends in `/v1`). `custom_model` is the model id; its
`[model_context_windows]` entry `custom/<custom_model>` is optional (see prompt budget below);
`custom_max_tokens` and
`custom_reasoning_effort` set its output cap and thinking effort. `CUSTOM_API_KEY` comes from the
environment or `keys.env` and may stay empty for a local server. The loader refuses to start with
`provider = custom` and an empty `custom_base_url`.

Optional extra HTTP headers for the custom endpoint go in `[ai_providers] custom_headers` as a one-line JSON object, for example `custom_headers = {"CommandCode-Session-Id": "llm-trader-bot"}` or `custom_headers = {"X-My-Header": "value"}`. The same mapping is sent by both `custom_protocol = openai` and `anthropic`; it is added to `User-Agent` (OpenAI protocol) or to `anthropic-version`/`x-api-key` (Anthropic protocol). An empty value or `{}` sends no extra headers. Invalid JSON, a non-object, an invalid header name, duplicate names differing only by case, or non-printable/oversized values abort configuration loading with a message naming `custom_headers`. The key applies only to `provider = custom`, not to the other providers.

Every provider gets the same retry policy (`src/utils/decorators.py`): a reply that failed for a
transient reason — `connection:`, `timeout:`, `overloaded:` (5xx, 529) or `rate_limit:` (429) — is
retried up to 5 times. With a configured retry timeframe the first four transient retry delays are nominally 60 s, 4, 16 and 64 min (jittered and capped by the deadline); the fifth
waits exactly until 15 minutes before the next candle of `timeframe` (a quarter of the frame for
frames under an hour) before making the last attempt. No new retry is scheduled once the deadline is reached. An
`authentication:` error is never retried, and neither is a `context_length:` error — the provider
rejected the prompt as larger than the model's context window, so resending the same prompt cannot help (see the prompt-budget section below). The SDK's own retries are off (`max_retries=0`), so the log
counts every attempt that happened.

## Verbosity and prompt budget

`[model_config] model_verbosity` controls the **new answer**, not how much history is carried
forward. `full` requests a complete Markdown research report: metrics, timeframe comparison,
indicator categories and interpretations, key levels, news impact, pattern evidence, educational
context, scenarios, risks and synthesis. Other modes retain their compact 3/5/13-line formats.
The token figures are narrative writing targets, excluding decision JSON and hidden reasoning.
`max_tokens` / provider-specific output caps bound the response; there is no post-generation
truncation or extra formatting call. Previous reasoning has **no separate length cap**;
the structured decision thesis is preferred when available, otherwise the sanitized narrative is
kept without length-based truncation.

`[prompt_budget] request_max_tokens` (default **100000 estimated input tokens**) protects the
whole request. Before each provider/model call, the guard also reserves
output capacity and a safety margin within the configured model context
window. Under pressure it omits lower-priority sections rather than cutting arbitrary tokens; if
protected content still cannot fit, no request is sent. Prior Python R/R feedback remains
protected. Response-schema/R/R checks validate decisions, not prompt length.

The known hosted targets carry provider-documented context windows in the code
(`PromptBudgetPolicy.DEFAULT_CONTEXT_WINDOWS`, following the providers' documentation — the bot
does not verify them live). `[model_context_windows]` in `config/models.ini` only overrides those
defaults. A `provider/model` without a window is **not** refused: the request is sent against
`request_max_tokens` alone, so any model a provider offers can be selected by name. Adding a window
(for a local server: the window actually loaded there, not an advertised maximum) only tightens the
estimate beforehand — it reserves the output cap and trims earlier. When a prompt still exceeds a
model's real window, the provider rejects it and the bot logs a `context_length:` error on that
cycle instead of guessing the window beforehand. There is no live `/models` lookup.

Only `muse-ember-1.1` is wired for Meta (window and price). Another Meta text model can be named
in `meta_model`, but add its price row to `model_pricing.json` first if you want a cost figure, and
check its supported `reasoning_effort` values: `muse-ember-1.0` additionally has a long-context
price tier above 200K input tokens, `max` is documented for `muse-ember-1.1/1.0`,
`muse-spark-1.3` and `muse-wonder-1.0` but unconfirmed for `muse-spark-1.2/1.1`, and
`muse-spark-1.3-contributor` rejects `max`. Contributor-mode variants send the prompt to Meta for
training, so they are not an option for this bot.

Local token budgets use `tiktoken`'s `cl100k_base` as an **estimate**, not a Gemini/DeepSeek-native
counter. Upgrading tiktoken does not supply those tokenizers or pricing. Recorded request usage
comes from the provider API (including Google thinking tokens); OpenRouter cost comes from its
generation endpoint when available. Google non-flash and DeepSeek dollar figures are rate-table
estimates, not invoice reconciliation; the current calculation does not apply cache-hit discounts.
Google models with `flash` in the name are treated as free tier and record no cost.

## Trade memory ranking

No embedding model is configured or loaded. `ChromaDB` persists trade experiences, semantic rules and blocked-entry
records as documents and metadata. Vector similarity is not used: `VectorMemoryService` ranks experiences by the
share of declared entry conditions that match the current query (ADX, RSI, ATR scale, volatility, MACD, Bollinger
position, volume state, Supertrend, choppiness, MFI, CMF, trend strength, sentiment and order-book bias), then by
recency, and ranks rules by evidence quality, freshness and contradiction penalty. Blocked feedback is selected by
age. The `[embedding]` section is ignored by the loader and can be deleted; `scripts/check_config_contract.py` flags it in an active config as unknown.

## Billing windows (`config/peak_rates.json`)

Some providers charge different rates at different hours — DeepSeek is half price off-peak
(Mon–Fri 01:00–04:00 and 06:00–10:00 UTC are peak; nights and the whole weekend are off-peak).
OpenCode Go and Command Code bill the same windows in reverse: `config/model_pricing.json` carries
their off-peak rates and the peak window multiplies them by 2, because both are consumed in monthly
dollar allowances rather than per-request invoices.
The bot applies that window when reporting cost, so the log shows the request's tokens, the cost
(reported by the provider when present, otherwise estimated) and the UTC clock of the request:
`Model call: 1,234 in + 567 out = 1,801 tokens, $0.007000 (off-peak x0.5 @ 04:30 UTC)`. The clock is
UTC because the windows are defined in UTC: a cycle that starts at the same local time every day
lands on the other side of a boundary when DST changes, and a `:04` cycle misses a window that
ends at `:00` by four minutes. On OpenCode Go the dollar figure is not an estimate — the response
carries `usage.opencode.allowance`, the amount the request drew from the monthly allowance, and
the bot reports that number with `, from provider` after the window label inside the same
parentheses (`(off-peak x0.5 @ 04:30 UTC, from provider)`); the window label then describes the
request, not the arithmetic.

Per-token rates live in `config/model_pricing.json` and are treated as the **base rates** the
multiplier scales: the DeepSeek API is stored at its peak price (off-peak halves it), OpenCode Go
and Command Code store their DeepSeek rows at the off-peak price (peak doubles them), and every
other model has no window at all. The table carries every model Go offers, the models at the top of OpenRouter's
public token ranking, and the current Gemini family, each row naming its source and date. A model
that is not listed reports no cost instead of guessing. `peak_rates.json` only declares *when* a
window applies and how it scales those rates. The file
is optional — copy `config/peak_rates.example.json` to `config/peak_rates.json`; without it the
defaults from `src/utils/peak_rates.py` apply and anything unlisted is billed flat. It is read at
startup, and each provider entry is merged over its built-in default, so list only what you
change:

```json
{
  "deepseek": {
    "models": ["deepseek-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro"],
    "peak_multiplier": 1.0,
    "off_peak_multiplier": 0.5,
    "peak_windows_utc": [
      {"days": ["mon-fri"], "start_utc": "01:00", "end_utc": "04:00"},
      {"days": ["mon-fri"], "start_utc": "06:00", "end_utc": "10:00"}
    ]
  }
}
```

| Field | Meaning |
|-------|---------|
| `models` | Models the entry covers (omitted = every model of that provider) |
| `peak_multiplier` / `off_peak_multiplier` | Scale applied to the base rates inside / outside the peak windows |
| `peak_windows_utc` | Peak windows. `days` takes single names or inclusive ranges (`["mon-fri"]`, `["sat","sun"]`); clock values are UTC, start-inclusive and end-exclusive |
| `_default` | Entry used for providers and models nobody listed (multiplier `1.0` = flat rates) |

## Jev classification

`[jev]` drives the shared Jev 1.14 client used by news classification/RAG ranking and post-mortem
lesson classification. `enabled = false` makes no requests; with `enabled = true` and the
provider's API key missing, provisioning logs a warning and leaves both classifiers off.

| Key | Meaning |
|---|---|
| `enabled` | `true` turns both Jev classifiers on |
| `provider` | `commandcode`, `opencode` or `openrouter`; picks the endpoint, model and API key below |
| `url` / `model` | Optional override; leave unset so `provider` picks the endpoint/model. Use trusted HTTPS endpoints without credentials. Another provider's registered host or default model is rejected |
| `timeout_seconds` | Positive hard limit in seconds on one call; a timeout fails open |
| `input_cost_per_million` | Optional fallback price per million input tokens when the response has no `usage.cost`; unset uses the provider's default |

| Provider | Endpoint | Model | Key | Default cost / 1M input tokens |
|---|---|---|---|---|
| `commandcode` | `https://api.commandcode.ai/provider/v1/systemone` | `typesafe/jev-1.14.0` | `COMMANDCODE_API_KEY` | 0.04 |
| `opencode` | `https://opencode.ai/inference/go/systemone/v1/systemone` | `jev-1.14` | `OPENCODE_API_KEY` | 0.042 |
| `openrouter` | `https://openrouter.ai/api/v1/decisions` | `typesafe/jev-1.14` | `OPENROUTER_API_KEY` | 0.042 |

Every call is one `POST {model, state, questions}` with `Authorization: Bearer <key>`. News
calls append to `<data_dir>/jev_news.jsonl` and post-mortem calls to
`<data_dir>/trading/jev_lessons.jsonl`; an error fails open and leaves the article or lesson
unclassified.

## Executor handoff

`[executor_api]` points at the separate executor service. `enabled = false` is paper mode: no
orders are sent over HTTP, and entry, SL/TP or an analysis CLOSE exit is simulated locally at the
observed price moved adversely by `slippage_percent`, with `transaction_fee_percent`, and booked
into history, statistics and the Brain.
With `enabled = true`, a decision is POSTed to `[executor_api] url`; HTTP 200 means **queued**, not
executed, and the verdict journal (`[executor_api] verdict_path`) plus the exit journal provide the
fill evidence that closes a trade. A local SL/TP trigger or CLOSE signal then records a pending or
unknown intent and the position stays open until the executor confirms.

## Directories

`[directories] data_dir` moves the whole runtime tree: trade database, statistics, brain ChromaDB,
metrics journals, the intent journal, the API-cost ledger (`api_costs.json`), the coin taxonomy
(`categories.json`), the news database and archive, the tracked Discord messages, the CoinGecko
market-data cache, the CoinGecko HTTP cache in `<data_dir>/cache/`, the DeFiLlama cache in
`<data_dir>/cache/`, the Fear & Greed market-data cache and the forwarding dead-letter queue
(`<data_dir>/trading/failed_forwards.jsonl`) all derive their path from it, so a custom data
directory does not split that state across two trees. A fresh directory therefore starts with an
empty history, statistics and cost ledger. Only the two executor journals stay outside it by
design: `[executor_api] verdict_path` and `exit_path` are a cross-service contract with the
executor (both sides must name the same file, so the `config/trading.ini.example` template pins them). Leave those
alone unless the executor's `LLM_TRADER_VERDICT_PATH` / `LLM_TRADER_EXIT_PATH` move too.
