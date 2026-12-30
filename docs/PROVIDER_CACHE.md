# Provider prompt caching

What each provider behind `PROVIDER` does with a repeated prompt prefix, which field reports it, and what that means for the bot. Anthropic is reached through `provider = custom` with `custom_protocol = anthropic`. Re-read the providers' own documentation before relying on a price or a lifetime; those change.

## Summary

| Provider | Field in the response | Caching | Minimum prefix | Lifetime | Read price |
|---|---|---|---|---|---|
| `opencode` | `usage.opencode.tokens.cache_read`, `cache_write_5m`, `cache_write_1h` | upstream's own, relayed | upstream's | upstream's | upstream's |
| `deepseek` | `usage.prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` | automatic, disk prefix | none published | "a few hours to a few days" | not published as a multiplier |
| `custom` (Anthropic protocol) | `usage.cache_creation_input_tokens`, `cache_read_input_tokens` | opt-in `cache_control` | 512 tokens (Opus 5.5) | 5 min, or 1 h | 0.1x, 0.05x on Opus 5.5 / Sonnet 5.5 |
| `openrouter` | `usage.prompt_tokens_details.cached_tokens`, `cache_write_tokens`, `cache_discount` | per upstream, sticky routing | upstream's | 60 min sticky | upstream's |
| `googleai` | `usageMetadata.cachedContentTokenCount` | implicit (Gemini 4), explicit `CachedContent` (Gemini ≤3) | model-specific | model-specific | model-specific |
| `commandcode` | `usage.prompt_tokens_details.cached_tokens` | whatever the upstream does | upstream's | upstream's | upstream's |
| `meta` | `usage.prompt_tokens_details.cached_tokens` | automatic prefix cache, no flag | not published | in-memory, evicted under pressure or after inactivity | $0.002/M cached input |

None of them offers an endpoint that answers "did my last call hit the cache". The only per-request evidence is the usage block of that request, which is what `UsageModel` and `cycles.jsonl` already record.

## opencode (gateway)

`usage.opencode.tokens` carries `input`, `output`, `reasoning`, `cache_read`, `cache_write_5m`, `cache_write_1h`, and `input` **excludes** cache reads and writes, so a cache hit shrinks `input` and grows `cache_read` on the same request.

The gateway does not define caching itself: it accepts OpenAI, Anthropic and Gemini request shapes and relays to the model's upstream, so the cache rules in force are the upstream's. Go documents one lever that matters here: send a stable `x-opencode-session` per conversation "so we can optimize routing and prompt caching". A per-request random session id defeats that; the bot's provisioner builds one id per provider + base URL + model, shared by every market on that model, persisted across restarts in `data/provider_sessions.json` (loaded at startup, atomically written when created).

Go responses also report `opencode.billing_source` (`free`, `balance`, `go`, `go-plus`, `byok`) and, on Go, `opencode.allowance`.

## deepseek

Automatic, no opt-in, no request field. The unit is a **cache prefix unit**, not a token block:

- a request persists a unit at the end of the user input and at the end of the model output;
- a shared prefix across requests is detected and persisted on its own;
- long inputs and outputs get units at fixed token intervals.

A later request hits only when it **fully matches** a persisted unit. So `A+B` then `A+B+C` hits on `A+B`, but `A+B` then `A+C` does not hit until the shared `A` has been persisted by the common-prefix detector. Best effort, no guarantee, cache build takes seconds, cleared within hours to days.

## custom (Anthropic protocol)

Opt-in: either one top-level `cache_control`, or up to 4 explicit breakpoints. Automatic mode puts the breakpoint on the last cacheable block, which in a prompt whose tail changes every request is the classic mistake — the hash includes the changing part and nothing is ever read. Explicit mode wants the breakpoint on the last block that is identical across the calls you want to share a cache.

- Writes: 1.25x base input for the 5-minute TTL, 2x for 1 hour. Reads: 0.1x, except 0.05x on Opus 5.5 and Sonnet 5.5.
- Minimum cacheable prefix: 512 tokens on Opus 5.5, 1024 on Opus 4.8/Sonnet 5, 4096 on Opus 4.6. Below it, nothing is cached and no error is raised.
- Lifetime is measured from the start of the request, so a long generation eats into it.
- Invalidation is positional: a change in `tools` invalidates everything, a change in `system` invalidates system and messages, a change in `tool_choice`, images, thinking budget or reasoning effort invalidates the message blocks. That last one means a run at a different effort starts from a cold cache.
- Cache is isolated per organization and per workspace, and a concurrent second request cannot read an entry the first one has not started writing yet.

## openrouter

Aggregator over the same upstreams, with one addition that matters: **sticky routing**. After a request that used caching, the following requests for that model go to the same upstream for up to 60 minutes of inactivity, otherwise the cache would be scattered across providers. Pass `session_id` (body or `x-session-id`) to pin it explicitly; without it the key is a hash of the first system and first user message, which for the bot changes every cycle.

Per-upstream rules it documents: OpenAI automatic from 1024 tokens with free writes before GPT-5.6 and 1.25x after, reads 0.25x or 0.5x; Anthropic 1.25x/2x writes and 0.1x reads; Gemini implicit.

## googleai

The usage field is `usageMetadata.cachedContentTokenCount`. Gemini 4 relies on implicit caching; explicit `CachedContent` objects exist only for Gemini 3 and older.

## commandcode

The Provider API sends requests to the upstream at its own rates; whatever prefix cache the upstream performs lands in `usage.prompt_tokens_details.cached_tokens`. The provider requires a session id: `CommandCode-Session-Id`, one stable printable ASCII value (up to 256 characters) per conversation, starting 2026-12-23 00:00 UTC on GOAT, Pro and Max; a missing id fails with 400 `session_id_required`. The bot's provisioner sends one `llm-trader-<16-char hex>` id per provider + base URL + model, shared by every market on that model, persisted across restarts in `data/provider_sessions.json` (loaded at startup, atomically written when created). Command Code's caching guide (https://commandcode.ai/guides/prompt-caching) names the same levers as OpenCode: static text first, dynamic text last, session routing; no Provider API cache control is documented, and the bot's prompt layout has not been measured against Command Code. OpenCode's equivalent is `x-opencode-session` (Go requires it). A `custom` provider pointed at Command Code (for example the Anthropic protocol) can add the same header through `[ai_providers] custom_headers`. Caching remains the upstream's and is not guaranteed by the session header alone. DeepSeek, OpenRouter, Google AI and Meta do not use a provider session header in this repo: their caching or sticky routing is upstream-side; Meta's optional `prompt_cache_key` is not sent.

## meta

Meta Model API caches repeated prompt prefixes automatically — no flag, key or breakpoint to manage. Chat Completions reports the hit at `usage.prompt_tokens_details.cached_tokens`, the first shape `BaseAIClient._cache_tokens` reads. Cached prefixes live in memory and are evicted under pressure or after inactivity; an optional `prompt_cache_key` can route repeat prefixes to the same backend at high volume, which this bot does not send. For `muse-ember-1.1` cached input is billed $0.002/M against $0.07/M uncached — but the bot's rate table does not discount cached tokens, so the dollar figure is an upper bound when a hit occurs. Like the other providers, a hit between 4-hour cycles is unlikely because the prefix changes every cycle.

## OpenCode Go measurement

Synthetic ~9.3k-token prompt, `deepseek-v4.1-flash`, `max_tokens = 8`, calls seconds apart:

| Case | cached / prompt tokens |
|---|---|
| identical prompt, same session, second call | 9,078 / 9,305 |
| same system, different user tail, same session | 9,078 / 9,305 |
| identical prompt, **new session id** | 0 / 9,305 |
| first line changed, same session | 0 |
| middle of the prefix changed, same session | 4,608 / 9,314 |
| same static prefix, different market tail (BTC → ETH), same session | 8,960 / 9,311 |

`trading-analysis-prompt-v2.74` (`src/analyzer/prompts/template_manager.py`) keeps the system prompt body before `## ACTIVE PARAMETERS` byte-identical across cycles, symbols, sub-daily frames and brain-threshold sets. The rules refer to `<ADX_STRONG>`, `<PRIMARY_TIMEFRAME>`, `<SYMBOL>` and the other named values; only the trailing `## ACTIVE PARAMETERS` table changes in that body. The user prompt carries the previous thesis, the earlier-cycle lines and the `### LAST CYCLE` section with its compact `LAST CYCLE FACTS` block, plus the fresh candle data and `## Computed This Cycle` (`pattern_quality`, `timeframe_alignment`, `local_structure`), so it varies per cycle while the system prompt stays the cacheable prefix. The daily-frame model-judged alignment wording is a separate body. OpenCode's session warming (https://opencode.ai/docs/warming/) would keep a cache warm with paid keep-alive calls every ~4 minutes; the bot does not do that.

## Attempt and cycle measurement

Two independent series, never one denominator:

- A **cycle** row in `cycles.jsonl` describes one market analysis: `latency_ms` (whole cycle), `stale`, and `prompt_tokens`/`cache_read_tokens` written only when the response reported them. Cycle percentiles and stale share are over cycle rows.
- An **attempt** is one actual SDK request. Command Code logs one result line `Provider attempt:` per attempt after it finishes, including parameter retries and decorator retries; the companion `Provider attempt start:` is informational and never counted. Fields: `provider`, `call_id` (shared by every attempt of one `chat_completion` call), `attempt` (1-based), `model`, `market`, `interval_ms`, `queue_ms`, `attempt_ms`, `outcome` (`ok` only when the SDK returned a response; `error` on exception or cancellation), `error`, `result_class`, `cause`. No prompt or secret is logged. Providers without these lines are measured from the pre-existing reply and retry log lines.
- `attempts` = result lines; `retries` = attempts with `attempt > 1` (or the existing `Retrying model` / `Retrying without it` lines where attempts are reconstructed from logs); `exhaustions` = existing decorator `API call to model ... failed/stopped after` lines, never inferred from `outcome=error` (a rejected reply is an SDK response and still counts `ok`).
- `ConnectTimeout` = attempts whose `error` or `cause` names `ConnectTimeout`, deduplicated to one count per attempt (`call_id` + `attempt`); the ratio is ConnectTimeout/attempts, not ConnectTimeout/cycles.
- `queue_ms` is the time from entering the Command Code spacing limiter to receiving a slot, including the lock wait; `interval_ms` is the actual start-to-start gap from the previous SDK attempt in the process (`-1` for the first attempt, missing data). Delayed share = attempts with `queue_ms > 0` over attempts that reported `queue_ms`; queue p50/p95 are over reported `queue_ms`. A window without these fields reports missing, not zero.
- Cache ratio = sum(`cache_read_tokens`)/sum(`prompt_tokens`) only over cycles that report both fields (an explicit zero counts; an absent field is missing); coverage = those cycles / all cycles in the window.
- Epochs are per provider and split at the provider's first `Provider attempt start:` line (or its first result line when the start is outside the loaded logs). Legacy lines before that start are combined with canonical lines after it for the same provider; legacy lines at or after the start are dropped so the same attempt is not counted twice. Legacy attribution uses the last cycle row before the line, including a cycle before the window start, never a future cycle.
- Missing data is reported as missing, not zero; percentiles are nearest-rank over observed values. A window before the attempt lines falls back to reconstructing attempts from `Model call:` replies + failed request errors + parameter retries, and takes retries, ConnectTimeout and exhaustions from the existing decorator and `handle_common_errors` lines; it has no queue or interval measurement.

## What this means for the bot

- The bot reads five usage shapes in one place (`BaseAIClient._cache_tokens`), records the two totals per cycle in `cycles.jsonl` only when the provider reported cache fields, and logs them when reported (including an explicit zero) or non-zero. A provider response with no cache fields is recorded as absent, not as an unmeasured zero; absence of the fields in `cycles.jsonl` means missing data, not a cache miss.
- Cost: `ModelPricing.get_cost` bills `cache_read_tokens` at the pricing row's `cache_read_per_million` when present and falls back to `input_per_million` otherwise. `prompt_tokens` includes cache reads for google, deepseek, commandcode and meta, so the cached part is subtracted; OpenCode's `prompt_tokens` excludes cache reads, so its cache read tokens are added on top. Cache write tokens are recorded but not priced by the rate table. OpenRouter uses the provider-reported total cost; `custom` has no rate-table cost.
- Consecutive cycles share the system-prompt prefix; the user prompt carries the previous thesis, the earlier-cycle list, the `LAST CYCLE FACTS` block and new prices, so the user part does not persist as a cached unit between cycles. Cache reads between cycles depend on the provider and the configured cadence.
- A second model call **inside the same cycle** is the one shape where a hit is plausible without reworking the prompt: the `## CONTRACT CORRECTION` retry resends the same system prompt and user prompt with only a violation list appended, which on DeepSeek extends the first call's user prefix. On Anthropic it would need an explicit `cache_control` breakpoint; the client sends none, so that path does not request caching. DeepSeek caching remains best effort.
- The 4-hour cadence rules out Anthropic caching between cycles (5-minute default, 1 hour with TTL at 2x the write price) and makes DeepSeek caching between cycles depend on the shared prefix surviving both the prompt change and the idle gap.
