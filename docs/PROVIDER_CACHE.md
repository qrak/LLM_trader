# Provider prompt caching

What each provider behind `PROVIDER` does with a repeated prompt prefix, which field reports it, and what that means for the bot. Checked against the providers' own documentation on 2026-12-07; re-read it before relying on a price or a lifetime, those change.

## Summary

| Provider | Field in the response | Caching | Minimum prefix | Lifetime | Read price |
|---|---|---|---|---|---|
| `opencode` | `usage.opencode.tokens.cache_read`, `cache_write_5m`, `cache_write_1h` | upstream's own, relayed | upstream's | upstream's | upstream's |
| `deepseek` | `usage.prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` | automatic, disk prefix | none published | "a few hours to a few days" | not published as a multiplier |
| `anthropic` | `usage.cache_creation_input_tokens`, `cache_read_input_tokens` | opt-in `cache_control` | 512 tokens (Opus 5.5) | 5 min, or 1 h | 0.1x, 0.05x on Opus 5.5 / Sonnet 5.5 |
| `openrouter` | `usage.prompt_tokens_details.cached_tokens`, `cache_write_tokens`, `cache_discount` | per upstream, sticky routing | upstream's | 60 min sticky | upstream's |
| `google` | `usageMetadata.cachedContentTokenCount` | implicit (Gemini 4), explicit `CachedContent` (Gemini ≤3) | model-specific | model-specific | model-specific |
| `commandcode` | `usage.prompt_tokens_details.cached_tokens` | whatever the upstream does | upstream's | upstream's | upstream's |
| `meta` | `usage.prompt_tokens_details.cached_tokens` | automatic prefix cache, no flag | not published | in-memory, evicted under pressure or after inactivity | $0.002/M cached input |

None of them offers an endpoint that answers "did my last call hit the cache". The only per-request evidence is the usage block of that request, which is what `UsageModel` and `cycles.jsonl` already record.

## opencode (gateway)

`usage.opencode.tokens` carries `input`, `output`, `reasoning`, `cache_read`, `cache_write_5m`, `cache_write_1h`, and `input` **excludes** cache reads and writes, so a cache hit shrinks `input` and grows `cache_read` on the same request.

The gateway does not define caching itself: it accepts OpenAI, Anthropic and Gemini request shapes and relays to the model's upstream, so the cache rules in force are the upstream's. Go documents one lever that matters here: send a stable `x-opencode-session` per conversation "so we can optimize routing and prompt caching". A per-request random session id defeats that; the bot's provisioner builds one id per process, which is stable for a run.

Go responses also report `opencode.billing_source` (`free`, `balance`, `go`, `go-plus`, `byok`) and, on Go, `opencode.allowance`.

## deepseek

Automatic, no opt-in, no request field. The unit is a **cache prefix unit**, not a token block:

- a request persists a unit at the end of the user input and at the end of the model output;
- a shared prefix across requests is detected and persisted on its own;
- long inputs and outputs get units at fixed token intervals.

A later request hits only when it **fully matches** a persisted unit. So `A+B` then `A+B+C` hits on `A+B`, but `A+B` then `A+C` does not hit until the shared `A` has been persisted by the common-prefix detector. Best effort, no guarantee, cache build takes seconds, cleared within hours to days.

## anthropic

Opt-in: either one top-level `cache_control`, or up to 4 explicit breakpoints. Automatic mode puts the breakpoint on the last cacheable block, which in a prompt whose tail changes every request is the classic mistake — the hash includes the changing part and nothing is ever read. Explicit mode wants the breakpoint on the last block that is identical across the calls you want to share a cache.

- Writes: 1.25x base input for the 5-minute TTL, 2x for 1 hour. Reads: 0.1x, except 0.05x on Opus 5.5 and Sonnet 5.5.
- Minimum cacheable prefix: 512 tokens on Opus 5.5, 1024 on Opus 4.8/Sonnet 5, 4096 on Opus 4.6. Below it, nothing is cached and no error is raised.
- Lifetime is measured from the start of the request, so a long generation eats into it.
- Invalidation is positional: a change in `tools` invalidates everything, a change in `system` invalidates system and messages, a change in `tool_choice`, images, thinking budget or reasoning effort invalidates the message blocks. That last one means a run at a different effort starts from a cold cache.
- Cache is isolated per organization and per workspace, and a concurrent second request cannot read an entry the first one has not started writing yet.

## openrouter

Aggregator over the same upstreams, with one addition that matters: **sticky routing**. After a request that used caching, the following requests for that model go to the same upstream for up to 60 minutes of inactivity, otherwise the cache would be scattered across providers. Pass `session_id` (body or `x-session-id`) to pin it explicitly; without it the key is a hash of the first system and first user message, which for the bot changes every cycle.

Per-upstream rules it documents: OpenAI automatic from 1024 tokens with free writes before GPT-5.6 and 1.25x after, reads 0.25x or 0.5x; Anthropic 1.25x/2x writes and 0.1x reads; Gemini implicit.

## google

The usage field is `usageMetadata.cachedContentTokenCount`. Gemini 4 relies on implicit caching; explicit `CachedContent` objects exist only for Gemini 3 and older.

## commandcode

The Provider API documents no caching feature, no cache header and no cache-control field: requests are relayed to the upstream at its own rates, and whatever the upstream reports lands in `usage.prompt_tokens_details.cached_tokens`. A live call on 2026-12-05 returned `{"cached_tokens": 0}`. The "99%+ cache hit rate" on its front page is a claim about its own CLI harness, not about this API.

## meta

Meta Model API caches repeated prompt prefixes automatically — no flag, key or breakpoint to manage. Chat Completions reports the hit at `usage.prompt_tokens_details.cached_tokens`, which is already the first shape `BaseAIClient._cache_tokens` reads, so no client change is needed to see it. Cached prefixes live in memory and are evicted under pressure or after inactivity; an optional `prompt_cache_key` can route repeat prefixes to the same backend at high volume, which this bot does not send. For `muse-ember-1.1` cached input is billed $0.002/M against $0.07/M uncached (checked against the pricing page on 2026-12-09) — but the bot's rate table does not discount cached tokens, so the dollar figure is an upper bound when a hit occurs. Like the other providers, a hit between 4-hour cycles is unlikely because the prefix changes every cycle.

## What this means for the bot

- The bot reads five usage shapes in one place (`BaseAIClient._cache_tokens`), records the two totals per cycle in `cycles.jsonl`, and logs them only when non-zero. That is the whole observable surface; nothing else needs to be added to see hits.
- On 2026-12-07 all four cycles reported `cache_read_tokens: 0` and `cache_write_tokens: 0`. That is expected rather than broken: consecutive cycles are 4 hours apart and share only a small prefix (measured at 3.3% on 2026-12-05), because the system prompt carries the previous thesis and the earlier-cycle list, and the user prompt carries new prices end to end.
- A second model call **inside the same cycle** is the one shape where a hit is plausible without reworking the prompt: the verification call would resend the same prompt with the first answer appended, which on DeepSeek is exactly the "end of model output" prefix unit, and on Anthropic is a prefix the first call wrote seconds earlier. Neither is guaranteed: DeepSeek is best effort, and Anthropic needs an explicit `cache_control` breakpoint placed before the appended answer, which the gateway does not document a way to set.
- The 4-hour cadence rules out Anthropic caching between cycles (5-minute default, 1 hour with TTL at 2x the write price) and makes DeepSeek caching between cycles depend on the shared prefix surviving both the prompt change and the idle gap.
