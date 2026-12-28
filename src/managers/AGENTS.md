# AGENTS.md — Managers

Scope `src/managers/`. Root [`AGENTS.md`](../../AGENTS.md) is canonical. Services: `risk_manager.py`, `persistence_manager.py` + `sqlite_trade_history.py`, `provider_orchestrator.py` + `model_manager.py` + `provider_types.py`, `post_mortem_repository.py`; `cycle_metrics.py` is the append-only observability journal. Every dependency arrives from the composition root — never construct one inside trading, dashboard or guard code.

## Risk manager

Signal safety layer: raw LLM signal → validated `RiskAssessment`.

```
SL/TP defaults = ATR × regime multipliers (aggressive 1.5/3.0, neutral 2.0/4.0, conservative 2.5/5.0); AI-provided levels are used when reasonable
SL max-distance 10% of entry; TP max-distance 50%; both re-applied after a side correction/fallback
SL below entry (LONG) / above (SHORT); TP above (LONG) / below (SHORT)
violation → friction recorded + dynamic default substituted
new entry: executable SL < max(1 × ATR, 1% of signal price, technical minimum max(2 × (fee + slippage) + spread, tick / price)) or ATR unavailable → HOLD before EV, never widened; a calculation failure rejects too (valid zero cost is allowed)
ATR > 3% → HIGH volatility; < 1.5% → LOW; else MEDIUM (kept in friction metadata)
```

- In: `TradingAnalysisModel` (signal, confidence, `entry_price`, `stop_loss`, `take_profit`, `position_size`), `MarketConditions` (price, ATR, volatility), and brain thresholds from `get_dynamic_thresholds()`; the manager exposes `validate_signal()` and `calculate_entry_parameters()` only (no `Position`/UPDATE/CLOSE input); the module-level `compute_technical_min_sl_fraction()` computes the entry cost floor. Out: `RiskAssessment` with `direction`, `entry_price`, `stop_loss`, `take_profit`, `quantity`, `size_pct`, `quote_amount`, `entry_fee`, `sl_distance_pct`, `tp_distance_pct`, `rr_ratio`, `volatility_level` and `regime_profile`.
- `RiskAssessment` also carries `model_stop_loss`/`model_take_profit` and `sl_source`/`tp_source` (`model` when the analysis supplied a valid level, `policy` after a max-distance clamp, missing/invalid level or side correction). Model levels are clamped by the SL 10% / TP 50% distance limits. `TradingStrategy` stores these fields on the position and rejects a new entry whose ATR is unavailable or whose executable SL is below `max(1 × ATR, 1% of signal price, technical minimum)` (see above) as HOLD before the EV gate; the model's stop is never widened. This minimum does not apply to position management.
- A regime profile cap may only tighten `MAX_POSITION_SIZE`, never raise it; an invalid cap raises `ValueError`.
- R:R is computed here, never rejected: the floor is `max(MIN_RR_ENTRY, brain rr_borderline_min)` (`rr_policy.py`); `MIN_RR_ENTRY` defaults to 1.0, the brain default is 0.0. The brain may raise the configured floor, never lower it, and only negative expectancy over ≥10 closed trades below 1.0 R/R pushes it to 0.5 or 1.0. Enforcement happens in `TradingStrategy`, which records `guard_type="rr_minimum"` as blocked-trade feedback.
- Friction lifecycle: `calculate_entry_parameters()` accumulates into `_last_frictions`, `TradingStrategy._open_new_position()` calls `get_and_clear_frictions()`, and each friction becomes `vector_memory.store_blocked_trade()`, so the brain learns from clamping.
- Sizing fallback when the model gives no `position_size`: by confidence, `position_size_fallback_high/medium/low`, capped by `max_position_size`. An invalid configured fallback falls back to the MEDIUM value and logs a warning.
- Missing fields → frictions, no exception. UPDATE with no position → "No existing position to update". Brain thresholds missing → loader defaults.

## Persistence

Single facade for positions, statistics, monitor state, previous/last analysis snapshots and trade history. Trade history is SQLite-only.

- Append: `save_trade_decision()` → `SQLiteTradeHistory.insert()`; failure raises (`RuntimeError` when no row id). Never continue on another store.
- `previous_response.json` stores the last response, its user prompt, technical indicators, a compact `cycle_facts` dict (price, last closed candle with volume ratio, indicators, prompt version, outcome) rendered into the next prompt's `LAST CYCLE FACTS` block, and up to 5 `earlier_responses`; `cycle_facts` is not copied into earlier entries.
- `save_position()`/`async_save_position()` fail loudly by default; an explicit `strict=False` is best-effort only. `load_position()` keeps a corrupt or unloadable `positions.json` as flat for exit/recovery paths; `load_position(strict=True)` raises instead, and the shared account reads every member strictly so an unreadable member blocks new entries as `portfolio_unavailable`. Missing files and valid `null` stay flat in both modes. `validate_loaded_position()` reports a corrupt or unloadable `positions.json` instead of treating it as flat.
- `positions.json` round-trips the v1 attribution fields (`policy_version`, entry/sl/tp/exit sources, `exit_reason`, model/initial levels, `profit_lock_events`, `shadow_rule_id`); missing fields load as `unknown`/`None` (missing data, not zero) and `validate_loaded_position()` accepts them.
- `load_trade_history()` exports from SQLite; `get_entry_decision_for_position()` queries by timestamp window plus optional symbol, skips malformed rows and returns `None` with a warning when absent.
- Dashboard routes reach history only through the injected `PersistenceManager`.
- Never read, write, fall back to or auto-migrate `trade_history.json`. Do not pass `json_path` — the constructor takes `logger` and `db_path` only.
- WAL + `synchronous=NORMAL` per connection; inserts coerce `TradeDecision` fields to stable column types; queries validate `ASC`/`DESC` and clamp pagination (`ValueError` before any SQL on a bad direction).
- `PostMortemRepository` keeps its own connection and an FTS5 virtual table beside the trade tables. Fresh databases create the six entry-condition columns; an existing `trade_post_mortem` is altered only by the explicitly invoked `scripts/migrate_post_mortem_conditions.py` (dry-run first, backup before `--apply`, stopped bot, verified no-op second run), never by startup or `_init_schema`. `get_relevant_post_mortems()` applies the 90-day TTL, condition scoring, newest-per-verdict dedupe and recency fill; `get_recent_post_mortems()` stays the dashboard’s unfiltered view; `get_post_mortem_for_trade(trade_id)` returns the latest row for that close for pending-lesson retry.

## Cycle metrics

- `append_cycle()` writes one JSONL line per analysis cycle; the schema is open and `load_cycles()` skips a torn last line instead of breaking the bot.
- Cost fields are recorded only when the provider layer measured them: `inference_cost_usd` (delta of the market's `ModelManager.usage_snapshot()` around the cycle, so parallel markets never book each other's calls), `prompt_tokens`, `completion_tokens`, `provider`, `model`. Count measured usage once per attempt, including replies rejected before retry. Leave unknown costs unset.
- `summarize()` returns `inference_cost` with `analyses`, `total_usd`, `per_analysis_usd` and `coverage`; non-numeric, bool, NaN, Inf and negative costs are ignored.
- Every analysed cycle also carries `confidence` and `confluence_factors` (declared model names, 0–100, missing or invalid dropped). They are the model's opinions after parsing and the pattern-quality overwrite — never a calibrated `P(win)`, never a statement about closed trades. `scripts/snapshot_results.py` strips both from the frozen public copy.
- `CostStorage.snapshot()` is the only cumulative read used for cost accounting; `record_usage()`, `save()` and `_load_or_create()` keep their semantics.

## Provider orchestrator

- `PromptBudgetPolicy` is built once (`_provision_utilities`) with the shared `TokenCounter` and injected into the brain and `ProviderOrchestrator`. Before the client call — including a model override — budget the actual model against its exact configured context-window key: reserve output, framing and a safety margin, and enforce the whole-request ceiling. A model without a configured window is sent against `request_max_tokens` alone (an invalid output reserve on a known window still fails **without an API call**); a prompt the provider rejects as too long returns `context_length:` and is not retried.
- Reduce only complete optional sections with unambiguous owned headers; duplicate or forged headers must not delete protected position, risk, schema or lesson sections; never mutate the caller's messages.
- Log `Full prompt content` at the prepared-request boundary, after reduction: `Bot.log` keeps the full text, the terminal shows `display_message` (OHLCV section truncated), and the dashboard live console gets `stream_message` `Full prompt content: <truncated>`; `skip_live_stream` excludes a record from the console.

| Provider | Client | Default model |
|---|---|---|
| `googleai` | `GoogleAIClient` | `google_studio_model` (`gemini-3.8-flash`) |
| `deepseek` | `DeepSeekClient` | `deepseek_model` (`deepseek-flash`) |
| `openrouter` | `OpenRouterClient` | `openrouter_base_model` (`google/gemini-3-flash-preview`) |
| `opencode` | `OpenAICompatibleClient` | `opencode_model` (`deepseek-v4.1-flash`) |
| `commandcode` | `OpenAICompatibleClient` | `commandcode_model` (`deepseek/deepseek-v4.1-flash`) |
| `meta` | `OpenAICompatibleClient` | `meta_model` (`muse-ember-1.1`) |
| `custom` | `OpenAICompatibleClient` or `AnthropicCompatibleClient` (`custom_protocol`) | `custom_model` |

- Every request is text-only: the chart image is rendered for Discord (the dashboard draws its own interactive charts) and never reaches a provider.
- Each market row builds exactly one provider — the composition root constructs only the client its row names (`Config.PROVIDER` of the bound config) — `ModelManager.send_prompt` calls the orchestrator directly, so markets sharing a provider send requests concurrently up to the provider's own concurrency limit (a `rate_limit:` reply is retried by the client policy), and there is no fallback to another provider, model or paid tier: a failed analysis logs the error and records `CycleState.FAILED`, not HOLD. Command Code and OpenCode clients send `CommandCode-Session-Id` and `x-opencode-session` respectively: one `llm-trader-<16-char hex>` id per provider + base URL + model, shared by every market on that model. `ProviderSessionStore` persists the mapping in `data/provider_sessions.json` (loaded at startup, written atomically when a new id is created), so ids survive restarts; `CompositionRoot.provider_sessions` mirrors the loaded values.
- Clients: `GoogleAIClient` (official `google.genai` SDK) and `OpenAICompatibleClient` (`AsyncOpenAI` with `max_retries=0` and per-provider `default_headers`) for everything else. OpenCode Go gets `User-Agent: llm-trader/1.0` plus the shared `x-opencode-session`; Command Code gets the same `User-Agent` plus the shared `CommandCode-Session-Id`; Meta Model API gets only the `User-Agent`; a `custom` endpoint (openai or anthropic protocol) adds the optional `[ai_providers] custom_headers` JSON object to its default headers. `OpenRouterClient` subclasses it for `extra_body.reasoning` and the generation-cost lookup, `DeepSeekClient` for the token log. `OpenAICompatibleClient` takes `retry_on_empty`; DeepSeek, OpenCode Go and Command Code opt in and reuse the same rejection-and-retry path for a reply without a usable JSON payload. `AnthropicCompatibleClient` posts the Messages API over `httpx` (system messages joined into `system`, `stop_reason` mapped to `finish_reason`).
- Calls use the shared `@retry_api_call` policy. The OpenAI-style path also uses the unsupported-parameter retry; the Anthropic client builds a Messages API body and posts it directly. Adding an OpenAI-style provider = one config block plus one branch in `ProvisioningMixin._provider_clients`.
- `_execute_with_param_retry()` strips an unsupported parameter and retries up to 3× with no sleep of its own. Filtered pre-emptively: `thinking_budget`, `thinking_config`, `freq_penalty`, `pres_penalty`; `OpenAICompatibleClient` also filters `openrouter_reasoning_effort` and moves `top_k` into `extra_body` (the SDK has no such keyword), while `OpenRouterClient` keeps that key and filters `presence_penalty`. A `top_k` the endpoint rejects in `extra_body` is not dropped by the retry, because that retry only strips keys it passed to `create()`. The Meta branch never sends `top_k` (nor temperature/top_p): Meta rejects `top_k` and its model config carries only `meta_max_tokens` + `meta_reasoning_effort`.
- `@retry_api_call` default is `max_retries=3`; provider clients use `@retry_api_call_default` (`max_retries=5`, `initial_delay=1`, `backoff_factor=2`, `max_delay=30`). A transient reply (`connection:`, `timeout:`, `overloaded:`, `rate_limit:`) waits 60 s × 4ⁿ, never past the deadline, and the fifth wait runs exactly to it; the deadline is 15 min before the next candle of the client's `retry_timeframe` (a quarter of the frame below 1 h), and no retry starts after it. Content rejections (empty, prose, truncated JSON) retry up to 5 times with 1, 2, 4, 8 and 16 s backoff (jittered, capped at 30 s). `authentication:` is never retried.
- Error classification: `rate_limit:`, `authentication:`, `timeout:`, `overloaded:`, `connection:` each maps to a distinct provider error; there is no fallback to another provider or model. `_sanitize_error_message()` redacts API keys in every error path.
- Cost via OpenRouter `get_generation_cost()` after the response. OpenCode Go uses the provider-reported cost when present (`usage.reported_cost` / `usage.opencode.allowance`, logged with `from provider`) and falls back to the notional rate table (`model_pricing.json` + `peak_rates.py`); Command Code has no per-request billing and always uses the rate table. Meta reports no `usage.cost`, so its cost is the flat rate table with no peak window. Google non-text parts are filtered silently. `get_metadata()` returns `None` for an unregistered provider → the caller emits provider-not-found. All providers down → analysis error (`CycleState.FAILED`), not HOLD.
