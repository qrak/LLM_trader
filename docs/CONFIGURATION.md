# Configuration

Runtime configuration lives in four gitignored files under `config/`; the tracked templates are
the matching `*.ini.example` files. The loader in `src/config/loader.py` is the single source of
truth for key names and validation — if this page and the loader disagree, the loader wins.

## Files

| File | Sections |
|------|----------|
| `config/trading.ini` | `[general]`, `[risk_management]`, `[executor_api]`, `[demo_trading]`, `[exchanges]`, `[decisions_gate]` |
| `config/models.ini` | `[ai_providers]`, `[model_config]`, `[prompt_budget]`, `[model_context_windows]`, `[embedding]` |
| `config/research.ini` | `[rag]`, `[research_team]`, `[social_sentiment]` |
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
reachable from the machine and from WireGuard peers (`http://10.0.0.1:8000/admin/`) and never
promises hot reload. Hand-editing the file remains supported. See
[SETTINGS_PANEL.md](SETTINGS_PANEL.md).

`[debug] logger_debug = true` records DEBUG messages and source locations in the local log
files after restart. Filter the daily `Bot.log` for `[DEBUG]` to see timings, prompt-budget
estimates and response validation without reading full model dumps. The terminal and dashboard
log stream stay at INFO and above. Set the flag to `false` and restart to stop recording DEBUG.

## Core settings

| Setting | Default | Description |
|---------|---------|-------------|
| `crypto_pair` | `BTC/USDT` (loader fallback; the key is normally required and the template ships `BTC/USDC`) | Any CCXT market the exchange lists; `ConfiguredSymbolGuard` rejects a decision that names another pair. |
| `timeframe` | required | Analysis candle timeframe. No default: startup aborts naming the key when it is missing. The template uses 4h. The prompt's trend labels and the brain's decay/freshness/reflection windows all derive from this value |
| `model_verbosity` | full | New-analysis detail: low (~300), medium (~800), high (~1500), full (~4000 narrative output tokens) |
| `provider` | `googleai` | The one AI provider (`googleai`, `openrouter`, `deepseek`, `opencode`, `commandcode`, `meta`, `custom`). There is no fallback to another provider or model. |
| `demo_quote_capital` | 10000 | Simulated capital (USDC) |
| `max_position_size` | 0.10 | Hard ceiling for a position as a fraction of capital; a regime profile may only tighten it, and the prompt renders the resulting effective caps |
| `min_rr_entry` | 0.0 | Baseline R/R floor for the entry gate (0 = no fixed floor; the brain can raise it) |
| `stop_loss_type` | `soft` | `hard` (interval polling) or `soft` (candle close). The template uses `hard` |
| `stop_loss_check_interval` | configured timeframe (template: 15m) | Hard-exit polling interval, `s`/`m`/`h`/`d`/`w` (`30s`, `15m`); must not exceed the timeframe, the shortest is `5s` |
| `take_profit_check_interval` | configured timeframe (template: 15m) | Same as `stop_loss_check_interval`, for the take-profit leg |
| `stop_loss_confirm_seconds` | 0 | Anti-wick guard for hard stops: require consecutive valid observations beyond the stop spanning this many seconds (`0` = first breach). A missing or invalid quote, a gap of at least two polling intervals, or a changed level resets confirmation. Polling does not prove what happened between samples |
| `take_profit_confirm_seconds` | 0 | Same as `stop_loss_confirm_seconds`, for the take-profit level |
| `enabled` (`[executor_api]`) | `true` | `false` = **paper mode**: no orders leave the bot, SL/TP/CLOSE exits are simulated at the real production price with `transaction_fee_percent` and booked into history, statistics and the Brain |
| `sl_breakeven_progress` | 0.5 | Fraction of the entry-to-TP distance required to move the SL to entry; the price must also be at least one entry buffer away. The bot does not widen the stop back (`0` disables that automatic move). It is evaluated only during a successful analysis cycle and only against a freshly fetched ticker price, and the bot applies it whichever decision the model sends: a worse proposal is clamped to the floor, a proposal the tightening policy rejects still leaves the floor in force. `0` does not permit widening a stop that already sits at or beyond the entry |
| `reference_exit_check_seconds` | 10 | How often the SL/TP is checked against the REAL market while a position is open and the executor is live (`0` = off). This is the stop that runs; the exchange leg is only a catastrophe backstop |
| `market_overview_max_age_hours` | 24 | Age (hours) at which the periodic RAG task rebuilds the market overview |
| `market_overview_read_max_age_hours` | 1 | Age (hours) at which a prompt read refreshes the market overview itself instead of serving the cached one |

CoinGecko source freshness is separate from overview build age. On rebuild, a source snapshot older than six hours triggers a refetch that bypasses the HTTP cache. If fresh data is unavailable, the prompt labels an older snapshot with a known source timestamp as historical, not current.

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
name. The opencode model advertises all three as supported for `deepseek-v4.1-flash` and accepted
`temperature 0.4` / `top_p 0.8` / `top_k 20` in a live call on 2026-12-08; the values are not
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
The token figures are narrative writing targets, excluding decision JSON and hidden reasoning —
not hard API limits. `max_tokens` / provider-specific output caps still apply; no post-generation
truncation or extra formatting call is used. Previous reasoning has **no separate length cap**;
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
generation endpoint when available. Google/DeepSeek dollar figures are rate-table estimates,
not invoice reconciliation; the current calculation does not apply cache-hit discounts.

## Embedding backend

The brain embeds trade records and queries with `BAAI/bge-base-en-v1.5`. The backend swaps how those
weights are loaded, not the vectors they produce.

| key | default | meaning |
|---|---|---|
| `[embedding] backend` | `torch` | `torch` loads `sentence-transformers`, which imports torch and transformers (about 20 s of startup and 0.5 GB of RAM on a slow host). `onnx` loads `OnnxEmbedder` (`onnxruntime` + `tokenizers`) and keeps torch out of the process. Both return normalized 768-dim vectors. Any other value aborts startup. |
| `[embedding] onnx_dir` | `<data_dir>/models/bge-base-en-v1.5-onnx` | Directory holding `model.onnx` and `tokenizer.json`. `scripts/prepare_embedding_onnx.py` fetches them and refuses to pass unless the ONNX vectors match torch at cosine ≥ 0.9999 (measured 0.99999994). |
| `[embedding] onnx_idle_release_seconds` | empty | With the `onnx` backend, drop the ONNX session after this many seconds without an embedding and reload it on the next one. The session is the largest block of the bot's memory (about 640 MB PSS measured on the ARM phone) and reloads in about 1 s, so a host short of RAM sets it; empty keeps the session loaded for the life of the process. Must be > 0. |

Pooling is CLS plus L2 normalization, exactly as the model's own `1_Pooling/config.json` declares, and
the ONNX export has to keep it. Both backends produce a 768-dim vector either way, so a mismatch in
pooling would change nothing visible while quietly degrading recall.

The backend also decides what is installed: `torch` needs `requirements-torch.txt` (torch and
sentence-transformers, ~1.6 GB), `onnx` needs nothing beyond `requirements.txt`, because `chromadb`
already pulls `onnxruntime` and `tokenizers`. Every launcher and CI ask
`scripts/check_requirements.py --extra-files`, which prints the torch file only when the config says
torch, so switching backends is a config edit plus a restart.

## Billing windows (`config/peak_rates.json`)

Some providers charge different rates at different hours — DeepSeek is half price off-peak
(Mon–Fri 01:00–04:00 and 06:00–10:00 UTC are peak; nights and the whole weekend are off-peak).
OpenCode Go and Command Code bill the same windows in reverse: `config/model_pricing.json` carries
their off-peak rates and the peak window multiplies them by 2, because both are consumed in monthly
dollar allowances rather than per-request invoices.
The bot applies that window when reporting cost, so the log shows the request's tokens, the cost
(reported by the provider when present, otherwise estimated) and the UTC clock of the request:
`Model call: 1,234 in + 567 out = 1,801 tokens, $0.007000 (off-peak x0.5 @ 08:16 UTC)`. The clock is
UTC because the windows are defined in UTC: a cycle that starts at the same local time every day
lands on the other side of a boundary when DST changes, and a `:04` cycle misses a window that
ends at `:00` by four minutes. On OpenCode Go the dollar figure is not an estimate — the response
carries `usage.opencode.allowance`, the amount the request drew from the monthly allowance, and
the bot reports that number with `, from provider` after the window; the window label then
describes the request, not the arithmetic.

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

## Decisions gate

`[decisions_gate]` asks a second model — OpenAI GPT-6 Luna Decisions through OpenRouter's alpha
`/api/alpha/decisions` path — to score the decision the bot just produced. It runs after the Python
validators and before the response is rendered, and it may only shrink the position size.

| Key | Meaning |
|---|---|
| `mode` | `off` makes no call at all; `shadow` calls the gate and writes the journal while the decision stays byte-identical; `size` additionally multiplies `position_size` |
| `url` / `model` | The endpoint and the decisions model; the alpha path is the only Decisions shape the configured `OPENROUTER_API_KEY` reaches, so a move to the GA `/v1/decisions` changes these two values and the client |
| `min_confidence_pct` | Below this confidence in its own answer the gate leaves the size alone |
| `timeout_seconds` | Hard limit on one gate call; a timeout fails open |

The state is compact on purpose (~1k tokens against the 19.5k-token analysis prompt): the decision
without its `confidence`, the entry snapshot's indicators, the last 20 candles and the
`direction / regime / ADX bucket` triple the brain's rules declare. Every call appends one line to
`<data_dir>/trading/decisions_gate.jsonl` — mode, answers, multiplier, latency, tokens and the API's own
`usage.cost`; nothing in that file reaches the public snapshot. A refusal, timeout or malformed body
leaves the decision and the size untouched and logs one warning.

## Executor handoff

`[executor_api]` points at the separate executor service. `enabled = false` sends nothing over
HTTP and books no close: only executor fill evidence closes a trade, so a local SL/TP hit or a
CLOSE signal leaves an `unknown` intent and the position stays open. With
`enabled = true`, a decision is POSTed to `[executor_api] url`; HTTP 200 means **queued**, not
executed, and the verdict journal (`[executor_api] verdict_path`) is the evidence of
what actually happened.

## Directories

`[directories] data_dir` moves the whole runtime tree: trade database, statistics, brain ChromaDB,
metrics journals, the intent journal, the API-cost ledger (`api_costs.json`), the coin taxonomy
(`categories.json`), the news database and archive, the tracked Discord messages, the CoinGecko
and Fear & Greed market-data cache and the forwarding dead-letter queue
(`<data_dir>/trading/failed_forwards.jsonl`) all derive their path from it, so a custom data
directory does not split that state across two trees. A fresh directory therefore starts with an
empty history, statistics and cost ledger. Only the two executor journals stay outside it by
design: `[executor_api] verdict_path` and `exit_path` are a cross-service contract with the
executor (both sides must name the same file, so the `config/trading.ini.example` template pins them). Leave those
alone unless the executor's `LLM_TRADER_VERDICT_PATH` / `LLM_TRADER_EXIT_PATH` move too.
