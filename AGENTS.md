# LLM_trader — agent rules

Repository `https://github.com/qrak/LLM_trader.git` · Python 3.13 · `.venv/` · run `python start.py` ·
live dashboard https://semanticsignal.qrak.org

## 0. How to use this file

- Root `AGENTS.md` is the single instruction authority in this repository, across all IDEs, agents and harnesses. IDE instruction files are non-authoritative pointers; `.github/workflows/*` defines CI execution only.
- This file holds system-wide policy. Area detail lives in the package file named in §13 — read it before editing that area, and add a missing area rule there, never here.
- Every rule is either a testable assertion or names the gate that proves it (§12.1). A rule with no gate is enforced by review.
- Deployment values (provider, executor mode, pair, sizes) change without this file. Read `config/*.ini` through `Config` before you assert any of them; §5 is orientation only.

## 1. System

Asyncio trading bot: market data, RAG news and the numeric indicator stack become BUY / SELL / HOLD decisions, one independent analysis per configured market row (pair + timeframe + exchange + LLM provider) in one process. Paper capital is shared by all pairs on the same exchange and market type (spot/futures; plus sandbox flag), while trade history, position and brain stay per market. Filled orders are executed by a separate service; this repository keeps the decision loop and books what the venue actually did. The chart image is rendered for Discord (the dashboard draws its own interactive charts) and never reaches the model.

```
DataFetcher → AnalysisEngine → ProviderOrchestrator → UnifiedParser
   (CCXT)      tech + pattern + RAG + brain      (one provider, text only)
      → GuardPipeline → RiskManager (SL/TP, size) → TradingStrategy → executor_api
      → venue fills → verdict/exit journal → booking → brain learning
```

## 2. Components

| Component | File | Responsibility | Must not |
|---|---|---|---|
| Brain (`TradingBrainService`) | `src/trading/brain.py` | Outcome-aware enricher: vector memory, reflection, calibration, confidence and rules injected into the prompt | Call an LLM, execute a trade or compute an indicator |
| Trade memory ranking | `src/trading/vector_memory.py`, `src/trading/vector_memory_context.py`, `src/trading/vector_memory_rules.py` | ChromaDB stores trade records; experiences rank by declared entry-condition match then recency, rules by evidence quality, freshness and contradiction penalty | Load an embedding model, call a vector query, or add `[embedding]`/torch/ONNX requirements |
| Analysis engine | `src/analyzer/analysis_engine.py` | Market data, 50+ indicators, patterns, prompt assembly, chart render for humans | Attach an image or a second model pass |
| RAG engine | `src/rag/rag_engine.py` | RSS news, article enrichment, fundamentals, relevance scoring, context retrieval | Call an LLM |
| Risk manager | `src/managers/risk_manager.py` | SL/TP safety clamps (10%/50%), technical-min SL rejection, sizing, signal validation, frictions | Reject on R:R (enforced in the strategy) |
| Provider orchestrator | `src/managers/provider_orchestrator.py` | Provider lifecycle, budget, retry deadline, parameter negotiation | Fall back to another provider, model or paid tier |
| Guard pipeline | `src/trading/guards/pipeline.py` | Pre-execution chain: configured symbol, max position size | Log, store or mutate state |
| Dashboard | `src/dashboard/server.py` | FastAPI + WebSocket read surface, performance analytics, brain state | Change backend logic or an API payload from UI code |

## 3. Lifecycle

### 3.1 Startup

`start.py` → `SingleInstanceLock` → event loop + `GracefulShutdownManager` → 9 startup stages driven by `start.py` (`_provision_*` methods in `src/composition/provisioners.py`):

1 `_provision_infrastructure` ExchangeManager, aiohttp session, KeyboardHandler
2 `_provision_utilities` FormatUtils, UnifiedParser, TokenCounter, PromptBudgetPolicy, TimeframeValidator, CategoryCollisionResolver
3 `_provision_platforms` CCXT market API, CoinGecko, Alternative.me, DeFiLlama, RSS client + body enricher
4 `_provision_rag_layer` RagEngine, NewsManager, LocalTaxonomyProvider, TickerManager
5 `_resolve_markets` + shared `CostStorage` — MarketRegistry and resolved market rows
6 `_provision_notifiers` Discord notifier with file handler, else console notifier
7 `_provision_market` per resolved market — `_provision_model_layer`, `_provision_analyzer_layer`, `_provision_trading_layer`, then `ExecutorHandler`
8 `_provision_dashboard_layer` DashboardServer, DashboardState, force-analysis event per market
9 Ready — startup summary

Invariant: every service is constructed in the composition layer and injected through `__init__`. Never construct a collaborator inside another service; never resolve a circular import with an in-function import — fix the wiring in the composition root.

### 3.2 Cycle

1. `AnalysisEngine.analyze_market()`: market data (OHLCV, order book, trade flow) → technicals + long-term + weekly macro → pattern engine → RAG context → brain context → one provider call → chart render in parallel, never on the critical path.
2. The model must name a specific invalidation trigger or HOLD.
3. `TradingStrategy._open_new_position()`: extract and validate the signal → create `OrderIntent` → `_reject_intent()` runs `GuardPipeline` (pass: READY_FOR_REVIEW; block: REJECTED, warning, HOLD, records a blocked event) → `RiskManager` assessment → `PortfolioRiskPolicy` (shared-account daily loss, exposure, open-position and loss-streak limits; a block discards the frictions and records a blocked event) → frictions stored as blocked trades → R:R gate `_check_entry_thresholds()` (`max(min_rr_entry, brain floor)`, config default 1.0, brain default 0.0; may REJECTED/HOLD).
4. `CycleCheckpointStore` keeps one terminal cycle state per analysis; `analyzing` is memory-only (`docs/STATE_MACHINES.md`).
5. `executor_api` forward when `[executor_api] enabled = true`; with `enabled = false` the bot is in paper mode and books its own simulated exits.
6. `PersistenceManager`: SQLite-only append to `trade_history.db`, no JSON fallback.
7. Frictions drain into `store_blocked_trade` for brain learning.
8. `ExitMonitor` soft at candle close, hard at the configured `stop_loss_check_interval`/`take_profit_check_interval` (template default `1m`); `PositionStatusMonitor.check_reference_exits()` runs on `reference_exit_check_seconds` against the real market and reschedules dynamically.
9. `TradingBrainService.update_from_closed_trade()`: vector memory → reflection when the interval is reached (best-practice → anti-pattern → AI-mistake → stop-width, sequentially), then rule retirement; stop-width reflection also runs when post-exit audits resolve.

Per cycle, the market's own `ModelManager.usage_snapshot()` is read before and after the LLM work and the delta is appended to the market's `trading/metrics/cycles.jsonl`; the shared `CostStorage` (`data/trading/api_costs.json`) books every call once for all markets (`inference_cost_usd`, `prompt_tokens`, `completion_tokens`, `cache_read_tokens`, `cache_write_tokens`). The last 20 measured costs feed the offline EV diagnostic; the prompt shows only the fee. Cache counters are measurement and change no decision.

### 3.3 Shutdown

`GracefulShutdownManager`: SIGINT/SIGTERM → drain active analysis → persist state → close providers → flush logs. A signal never asks for confirmation; only the console `Ctrl+C` path does. Each callback is bounded (15 s, 60 s total) and named in the log when abandoned, and an exit that still has non-daemon threads is forced after 8 s. The keyboard handler stops manually with state preservation. With several markets `_run_markets` supervises each loop: a market whose loop raises is logged at once and stopped while the others keep trading, the process exits 1 once no loop is left; an accepted reload (dashboard or Shift+R) stops every loop so the launcher's exit-42 restart happens.

## 4. State and data

### 4.1 Learning loop

Closed trade → `BrainExperienceRecorder` → ChromaDB. Matched semantic rules get validation or contradiction counters (except `stop_policy`); at the reflection interval the three closed-trade loops plus stop-width reflection run sequentially, and stop-width reflection also runs when post-exit audits resolve; the next cycle reads the store and ranks trades and rules by the declared conditions, evidence and recency.

- Condition matching and its tolerances are specified in `src/trading/AGENTS.md`; do not restate them here or in the prompt.
- Active semantic rules are durable learned policy: never deleted by age, only deactivated by evidence. Inactive old rules may be pruned as storage maintenance.
- Rule ranking is soft: evidence quality (56%), timeframe-aware freshness (33%), minus a contradiction penalty (11%).
- A rule declares the direction, regime, ADX bucket and entry confidence it was learned under, plus (for best-practice) exit profile or (for `stop_policy`) volatility and timeframe; the prompt prints that scope in front of the text. A declared scope mismatch, a declared `UNKNOWN` value, or a declared ADX bucket without a current ADX withholds the rule from the prompt, not prefixed and not deleted from the store; a rule with no declared scope stays eligible and direction is not compared because the next decision's side is unknown. `stop_policy` requires its full declared context and is matched on regime, ADX bucket, volatility and timeframe; it is excluded from the top-3 generic rules and renders (up to two) in the separate advisory stop-width section. `ai_mistake` rules are withheld unless the current market is non-trending. `LearnedRuleFilter` and rule validation feedback use the same matcher, with declared entry confidence required for `ai_mistake`.
- A best-practice rule needs statistical and economic evidence. The Holm–Bonferroni family is every closed-trade pattern group (`direction|regime|ADX bucket|exit profile`) with at least 3 closed trades, selected without looking at its win rate or P&L; after the correction the rule must also have at least 3 wins, at least 60% win rate, positive `expectancy_pct` (above 0 after rounding to 0.01%) and a one-sided exact Fisher test of the group's wins/losses against the other closed trades (`TradePatternAnalyzer.fisher_exact_greater`) passing the Holm-adjusted α = 0.05. Storing also needs ≥5 total wins, ≥10 closed trades and a baseline rate strictly inside (0, 1). Metadata carries `evidence_method` (`fisher_exact_one_sided`), `evidence_baseline_win_rate` (win rate on the other trades), `evidence_p_value`, `evidence_alpha` (the applied threshold, or `0.0` when withheld), `evidence_tested_at` and `expectancy_pct`; the text cites the comparison group, `n` and expectancy. `rule_evidence_supported` requires the Fisher method, p ≤ alpha and positive expectancy, so rules storing binomial evidence are withheld until re-tested. Every reflection re-evaluates active best-practice rules whose group exists: a failing rule is re-stored under the same ID with updated text and counters, `evidence_alpha = 0.0`, and returns to the prompt only after passing again. Loss, corrective and AI-mistake rules are not subject to this evidence gate. The 5% bound is per reflection family, not across the bot's lifetime.
- `stop_policy` is advisory and never a hard gate: one `rule_stop_policy_*` per declared `timeframe|direction|regime|volatility|ADX bucket` context; unchanged-stop trades are bucketed by initial SL width (<1.25 / 1.25-1.5 / >=1.5 ATR), requiring ≥3 trades in each of at least two buckets and ≥6 total, with Wilson 95% CIs and an `evidence_strength` label. TP overshoot evidence needs ≥5 audited trades in that context and can be emitted without two SL buckets, without recommending an optimal TP. Reflection refreshes changed rules periodically and on post-exit audit resolution, deactivates contexts without enough current evidence and reactivates them when it returns, and measures freshness from `evidence_latest_at` rather than creation or reflection time; up to two matching rules render in the separate advisory section, not the top-3 generic list.
- Re-synthesising a rule under the same id keeps its counters, first-seen timestamp and retirement state; a retired id returns only through `python scripts/brain_rules.py reactivate --id <rule>`, except a `stop_policy` rule whose context regains sufficient evidence (reflection reactivates it explicitly).
- Rule validation feedback is idempotent per closed trade: `update_rule_validation_feedback()` updates every matching active rule except `stop_policy`, records the `event_id` in each rule's bounded `feedback_event_ids` list (last 200) and skips a repeated event; a storage failure is raised so the caller can retry the lesson. A loss-rule classification flip deactivates the superseded sibling with `auto: superseded by <rule_id>`.
- `scripts/brain_rule_audit.py` reads a brain store read-only, reports duplicate rule families (best-practice by direction/regime/ADX/exit profile, anti-pattern and corrective together as one loss family, AI-mistake by type/confidence, `stop_policy` by direction/regime/volatility/ADX/timeframe), recomputes reflections on an isolated copy and prints added/removed/changed rules while proving the source fingerprint is unchanged; the source is never rewritten.
- A closed trade's lesson is journaled as `lesson_pending` before the post-mortem and is later marked `lesson_completed` or `lesson_skipped` (a storage failure stays pending); `retry_pending_lessons()` runs on analysis and reconciliation, verifies the durable post-mortem row and retries storage without double-counting a stored experience (`experience_exists`). A duplicate executor exit clears only the matching local position.
- `scripts/evaluation_report.py` is read-only and observational; the only counterfactual is a `shadow_rule_id` block. It never changes configuration or activates policy.
- Surprise ratio `|realized − expected| / max(|expected|, 0.01)` is computed at close; a rule's text carries its average, and a best-practice rule above 1.5 carries `⚠️ high surprise` so the model discounts lucky outcomes.
- Every prompt build logs one `Brain recall:` line in the fixed order `trades`, `rules_active`, `rules_served`, `rules_scope_matched`, `rules_evidence_withheld`, `rules_scope_suppressed`, `blocked`, `journal`, `brain_tokens`, so injected context is auditable without re-reading the prompt. `rules_active` is the active count in the store; `rules_served` counts the rule lines still present in the final brain context after the 3-rule limit and the brain token budget, while the two withheld counters name candidates removed by the evidence and scope gates. If the request-level `prepare_messages` later drops the optional rules section, it clears the recorded served IDs and logs `Brain rule recall corrected after request budget`. The dashboard adds `evidence_supported`, `prompt_eligible` (evidence and scope pass) and `prompt_exclusion` (`evidence`, `scope`, `limit`, `budget`, `not_served` or null); `prompt_included` is true only for IDs recorded as served in the last prompt. Its scope check uses the recorded snapshot's trend and ADX with the same missing-ADX rule as the prompt builder; the prompt additionally withholds rules with declared `UNKNOWN` conditions and `ai_mistake` rules outside the non-trending premise.

### 4.2 Trade persistence

- Trade history is SQLite-only at `data/markets/<market_id>/trading/trade_history.db` (one per market row), through `SQLiteTradeHistory` and `PersistenceManager`.
- **Markets:** `[general] crypto_pairs`/`timeframes` (+ optional `pair_exchanges`, `pair_providers`) pair by index into `MarketSpec` rows (`src/config/markets.py`). The composition root binds one `Config.for_market(spec, data_dir)` per row and builds that row's services from it; process services (exchanges, HTTP, RAG, notifier client, dashboard, `CostStorage`) are built once from the unbound `Config`, whose `CRYPTO_PAIR`/`TIMEFRAME`/`PROVIDER` raise with more than one row. Several rows are paper-only. `MarketRegistry` pins `auto` exchanges and refuses a start that drops a market holding an open position. **Shared capital:** one `TradingAccountService` per exchange + market type + sandbox (including inactive markets recorded in `data/markets/index.json`) funds every member with one `demo_quote_capital` initial amount; its realized P&L across their closed trades sets sizing/guard/prompt/EV capital and sums open allocations. Per-market history, position, brain and `statistics.json` stay separate; `TradingAccountService` is the only shared-account implementation. Gate: `pytest tests/domain_infra/test_market_table.py tests/domain_infra/test_multi_market_composition.py tests/domain_trading/test_shared_capital_account.py`.
- Runtime code never reads, writes or auto-migrates `trade_history.json`; `.json.migrated` files are backups, not inputs.
- `PersistenceManager.save_trade_decision()` fails loudly when SQLite fails. Never add a JSON fallback.
- Dashboard, brain entry lookup and query scripts reach history only through injected persistence or SQLite APIs.
- `positions.json` round-trips the v1 attribution fields (`policy_version`, entry/sl/tp/exit sources, `exit_reason`, model/initial levels, `profit_lock_events`, `shadow_rule_id`); missing fields load as `unknown`/`None` (missing data, not zero), and experiences carry the same contract plus net PnL details.
- **Zero backward compatibility, zero startup clutter.** `src/` and `start.py` stay canonical. Never run a data or schema migration, rehydration or legacy fallback during startup or service init. An explicit, testable migration runs from a separately invoked `scripts/` command; reading or normalising in memory without writing back is not a migration. Never add `sys.path.insert` or a startup rehydration loop to `start.py`.
- **Classes first in `src/utils/`**: utility services are classes (`TokenCounter`, `PromptBudgetPolicy`, `PeakRates`). Allowed module-level helpers: `data_utils`, `time_utils`, `indicator_classifier`, `pattern_recency`, `format_utils`, `profiler`, plus decorator factories in `decorators.py`; do not add new standalone helpers outside those exceptions (§10.4).

## 5. Configuration

Operator values live in the gitignored `config/trading.ini`, `config/models.ini`, `config/research.ini` and `config/app.ini`; the tracked templates are the matching `*.ini.example` files.

- **Frame:** `timeframes` lives in `[general]` (one per market row) and a consumer reads its row's frame only through the bound `Config.TIMEFRAME` / `Config.TIMEFRAME_MINUTES`. A literal `"4h"` or `240` outside `TimeframeValidator` and the `DataFetcher` macro constants is a defect.
- **Prompt consumes config too:** `build_system_prompt()` and `build_response_template()` render `Config.TIMEFRAME`; a frame embedded in a sentence is still a literal, and the AST gate matches only a whole string constant. Render gate: `tests/domain_infra/test_config_propagation.py`.
- **No consumer defaults:** a consumer never carries its own default — the default lives in the loader or nowhere. A missing required key aborts startup naming file and key (`Config.REQUIRED_CONFIG_KEYS`).
- **Prompt prose mirrors runtime:** position caps come from `RegimeRiskProfileSelector.effective_caps(MAX_POSITION_SIZE)`, thresholds from `src/trading/threshold_defaults.py`. A hardcoded `10%` or a second `.get(key, default)` is the same defect as a hardcoded `4h`. An unresolvable value is an error, never a plausible substitute.
- **Restart-scoped only:** `Config` is read once at import and services bind at startup. Nothing may advertise `hot`/`cycle` application until a real reload exists; the settings desk writes for the next start and never claims a running process picked it up.
- **New key:** ships in one change with the owning `config/<file>.ini.example`, `Config.REQUIRED_CONFIG_KEYS` (when the runtime cannot work without it), `docs/CONFIGURATION.md` and the contract test.
- **New section:** add it to exactly one `config/<file>.ini.example` and to the §5 file table in `docs/CONFIGURATION.md` (the contract gate fails on a duplicate or an unlisted template).
- **Evidence:** startup logs `Effective configuration: ...` once. Quote that line to prove the ini reached the process; never assume it.

## 6. Layout

```
start.py                      entry point, CompositionRoot, SingleInstanceLock
src/app.py                    BotServices and CryptoTradingBot wiring
src/composition/              provisioners.py, startup_support.py
src/trading/                  brain, strategy, exit monitor, vector memory, executor reconciliation,
                              regime risk profile, statistics, guards/
src/analyzer/                 analysis engine, technical calculator, pattern_engine/, prompts/, formatters/, data_fetcher
src/rag/                      rag engine, news manager, news_ingestion/
src/managers/                 risk, persistence, sqlite history, provider orchestrator, model manager
src/dashboard/                server.py, routers/, static/
src/indicators/               65 Numba indicator functions
src/platforms/                provider clients, exchange APIs
src/parsing/                  UnifiedParser
src/mcp_tools/                read-only MCP server (trade history, brain recall)
src/utils/                    profiler, token counter, decorators, time_utils
scripts/                      check_*.py gates, publish/report CLIs, launchers
docs/                         FEATURES, STATE_MACHINES, SETUP, CONFIGURATION, SETTINGS_PANEL, PUBLIC-NUMBERS, MCP, PROVIDER_CACHE, changelog archives
tests/                        domain_{trading,brain,rag_indicators,infra}
data/, logs/Bot/YYYY_MM_DD/   runtime state (not committed) and logs
```

## 7. Integrations

- Exchanges: Binance, KuCoin, MEXC, Hyperliquid via CCXT. An unknown ccxt id is logged and skipped, never reported as an outage.
- Market data: CoinGecko, Alternative.me, DeFiLlama, CCXT.
- AI providers: exactly one per market row (`pair_providers`, `default` = `[ai_providers] provider`), and no fallback — Command Code, OpenCode Go, DeepSeek, OpenRouter, Google AI, Meta Model API, and `custom` (OpenAI- or Anthropic-compatible). Markets sharing one provider call it concurrently: there is no per-request lock or semaphore, the provider's own concurrency limit applies, and a `rate_limit:` reply is retried by the client retry policy. Command Code additionally spaces request starts: one process-wide 1 s limiter, shared by every Command Code market, model and base URL, holds each SDK attempt (initial, parameter retry and decorator retry) until its slot, so attempt starts are at least 1 s apart. The first attempt in a process starts immediately, and a retry backoff shorter than the interval waits only for the remainder, never an extra second. The limiter object is owned by the composition root and shared only within one process; an accepted configuration reload stops the loops and restarts the process (exit 42), so it gets a fresh limiter, and no limiter state is persisted. Every Command Code attempt logs its queue wait and the actual interval from the previous attempt start (`Provider attempt: ... interval_ms=<ms|-1> queue_ms=<ms>`, first attempt `interval_ms=-1` as missing). Command Code sends `CommandCode-Session-Id` and OpenCode sends `x-opencode-session`, one stable printable session id per provider + base URL + model, shared by every market on that model so they reuse one prompt cache; ids persist across restarts in `data/provider_sessions.json` and are written atomically when created. DeepSeek, OpenRouter, Google AI and Meta do not use a session header (upstream caching/routing); a `custom` endpoint can add one through `custom_headers`.
- Decision gate: OpenRouter alpha Decisions endpoint (`/api/alpha/decisions`, `openai/gpt-6-luna-decisions`) over the same `OPENROUTER_API_KEY`; it scores an entry and may only shrink the size (`[decisions_gate] mode = off|shadow|size`), never veto.
- Execution: external `llm_trader_executor` over HTTP, which places venue orders, writes the verdict/exit journals the bot reads, and is the only source of a real fill.
- News: CoinDesk, CoinTelegraph, Decrypt, CryptoSlate RSS plus full-article enrichment over plain HTTP.

## 8. Operational rules

Terminal, all agents:

- One command per tool call.
- Never send control-key text (`^U`, `^C`, `^[`); on Windows PowerShell it becomes part of the command name.
- Never send follow-up probes or marker echoes (`Write-Output $LASTEXITCODE`, `echo DONE`, a flush command) to recover truncated output.
- Never chain validation commands with `;`, `&&`, assignment, redirect or readback in one line.
- Incomplete or malformed output is not a pass: rerun the exact command once with a generous timeout, or trust the user's visible terminal.
- For pytest, trust only raw output from a direct pytest command.

Setup, start and test commands live in `README.md`; lint and type-check commands live in §12 and `CONTRIBUTING.md`; this file documents architecture and policy.

Safety:

- Execution mode is a config fact: with `[executor_api] enabled = true` intents are forwarded to the executor on the venue; with `enabled = false` the bot is in paper mode and books its own simulated exits. Check the value before describing the mode.
- Hard SL/TP exits run at the configured `stop_loss_check_interval`/`take_profit_check_interval` (template default `1m`), soft exits at candle close.
- Max position 10% of the shared paper account; one account per exchange + market type (spot/futures) + sandbox, each starting with $10,000 simulated capital at a 0.075% fee and 0.05% per-side slippage model.
- Fail closed when governance or risk validation cannot decide safely.

## 9. Documentation governance

- All behavioural policy changes are documented here or in the owning package file.
- Never introduce an IDE-specific policy file (Copilot, Claude, Windsurf) as authority; a pointer file is allowed and must contain no policy of its own.
- `.github/workflows/*` may define CI execution only; its comments never replace policy.
- A command, validation rule or safety guard change updates its AGENTS section in the same change.
- Before merge, search for stale references to removed instruction files.
- A new mechanical rule ships with its row in §12.1 and a test that fails when the gate is removed.

A fact belongs in exactly one document and is linked from the rest, never copied:

| File | Scope |
|---|---|
| `README.md` | What the project is, performance, comparison, quick start |
| `AGENTS.md` + package files | Policy, architecture, conventions, gates |
| `docs/FEATURES.md` | Every feature with its implementing file |
| `docs/STATE_MACHINES.md` | Every stored or derived lifecycle, its evidence and surface |
| `docs/SETUP.md` | Requirements, platform scripts, secrets, deployment |
| `docs/CONFIGURATION.md` | Every config key, prompt budget, billing windows, executor handoff |
| `docs/SETTINGS_PANEL.md` | Settings desk: access, tabs, validation, restart |
| `docs/PUBLIC-NUMBERS.md` | Ledger snapshot → `claims.json` → site publication chain and gate |
| `docs/MCP.md` | Read-only MCP server for trade history and brain recall |
| `docs/PROVIDER_CACHE.md` | Provider prompt-cache fields, lifetimes and measurements |
| `docs/README.md` | Documentation index |
| `CHANGELOG.md` | Dated changes with the run that verified them |

`python scripts/check_agents_md.py` fails when a path quoted in an AGENTS file or in a reader-facing doc (`README.md`, `CONTRIBUTING.md`, `docs/*.md`) no longer exists. Run it after any rename; CI runs it on every push.

### 9.1 Current-state writing

- Write only what exists and is active now. Delete entries for removed, absent, retired, disabled or backup-only things; never describe their absence, removal or history.
- Every path, file, service, plugin and command named must exist and work; verify with `test -e`/`command -v` before saving. `python scripts/check_agents_md.py` gates quoted paths.
- Before finishing any edit, grep the edited sections for `removed|usuni|no longer|formerly|previously|not installed|absent|retired|disabled|backup|restore|migrated|history` and delete or rewrite every hit that is not an active prohibition.
- A statement that cannot be verified against the current host is not written.
- History belongs in the commit message, change description or `CHANGELOG.md`, not in `AGENTS.md` or docs.

## 10. Code conventions

### 10.1 Comments and docstrings

No comments, no docstrings, no bare string standing in for one. A `#` comment in Python or `//` in JS/CSS/HTML is deleted on sight; only machine directives survive (`# noqa`, `# type: ignore`, `# pylint:`, `# pragma:`, `/* eslint-disable */`). Names, signatures and types explain the code. Reasoning belongs in the commit message, the change description or an AGENTS file. Gate: `python scripts/check_comment_policy.py`.

### 10.2 Line length, unused parameters, prompt text

- 120 characters of code per line, the limit `.pylintrc` declares. Gate: `python scripts/check_line_length.py`, which scans `src/`, `scripts/` and `start.py`, never `tests/`, and ignores string and comment content so prompt and log bytes stay unchanged.
- No parameter nobody reads: `ruff check src scripts start.py` selects the `ARG` rules through `ruff.toml`. When one fires, find out why the value was passed (`git log -S '<parameter>' -- <file>`, `python scripts/check_dead_symbols.py --symbol <name>`), then wire it or delete it with every call-site argument in the same change. A signature dictated by an abstract method, base hook or protocol keeps the parameter marked `# noqa: ARG002` with the contract named in the change description.
- Prompt prose is data: static sections live in `src/analyzer/prompts/prompt_text.py`, values are computed in `template_manager.py`, and no triple-quoted block starts at column zero inside a method.

### 10.3 Architecture

- Dependency injection only: `logger`, `config` and collaborators arrive through `__init__`; the single composition root is `start.py`.
- `self.logger`, never `self._logger` — `@retry_async` reads `instance.logger`.
- No standalone functions in `src/app.py`, no loose helper modules: a concern is a class wired once from `start.py`; utilities live in `src/utils/` (classes first; existing helpers in §4).
- Top-level imports only; an in-function import that dodges a circular import means the wiring is wrong (`Pylint C0415`).
- No `sys.path` manipulation, no startup rehydration loops (§4.2).

### 10.4 Classes before free functions

- A private helper used by one class is a `@staticmethod`/`@classmethod` of that class, never a loose `def` beside it. Gate: `python scripts/check_loose_helpers.py` (`ALLOWLIST` carries an accepted exception with its reason).
- A new helper family is a class: stateful behaviour is a class instantiated once in `start.py`; a stateless family is one class of `@staticmethod`s (`NewsBoilerplateCleaner`, `ArticleBodyTextExtractor`, `ExitRecords`, `TradeHistoryReader`).
- A free function survives only as a decorator factory (`retry_async`, `retry_api_call`), a `numba` kernel (`@njit` cannot compile a method), a framework entry point that must be free (MCP tool, FastAPI route, `main()`), or a pure function shared by two or more classes — named in the package file or the change description.
- Module order: constants, helper functions, classes, module API. A `def` between two `class` statements is a defect.

### 10.5 Types and data

- Types are known: read attributes and call methods. `getattr` / `hasattr` / `isinstance` on a value whose annotation states its type is a defect — it turns a broken contract into a silent default. `TradeDecision` and `Position` are `@dataclass(slots=True)` with fixed fields.
- A guard is legitimate only where the type genuinely cannot be known: raw LLM/API/JSON payloads (`dict | None`), third-party objects typed `Any`, exception classification, a declared `X | Y` union, `sys.frozen`. The annotation says so. Tests and `scripts/` are exempt.
- The strategy surface is a contract: call `position_snapshot_token()`, `protection_snapshot()`, `protection_loosening_reason()`, `reconcile_local_position()`, `resolve_position_intents_after_forward()` and the one-shot `take_*()` readers directly. A double implements the method instead of making the caller duck-type it.
- Every human-facing timestamp goes through `src/utils/time_utils.py`: `utc_stamp()` UTC text, `utc_and_local()` paired label, `local_stamp()`/`day_stamp()` for log lines and folders. Trading arithmetic, persistence and TTLs stay on UTC epoch or aware UTC datetimes.
- Raw payloads from an LLM or API are `dict | None` and read with `.get()`.
- `TradeDecision` carries no `order_type` / `reduce_only`; those come from `ENTRY_ORDER_TYPE` and `analysis.get("reduce_only", False)`.
- Validate numbers at the boundary: NaN/Inf rejected where they enter (`_parse_finite_number`, `math.isfinite` for timestamps), `serialize_for_json` maps NaN/Inf to `None`.
- `SerializableMixin.from_dict(to_dict(obj))` round-trips nested tuples and datetimes.

### 10.6 Errors and retries

- Narrow exception handling: no bare `except:`. A broad `except Exception` is a deliberate fail-open or fail-closed decision explained in the package file or the change description. Never fix a bug by catching and ignoring.
- Every queue eviction is logged with context; every `asyncio.gather` handles per-task exceptions explicitly.
- No hand-rolled retry loops: `@retry_async` for network and exchange calls, `@retry_api_call` for provider calls.
- A readiness wait is not a retry loop: `CryptoTradingBot._await_exchange_connectivity` waits in `run()` for a tradable market, sleeps through `_interruptible_sleep`, and keeps per-call retries in the decorators.
- Every retried AI call names its reason: a provider error carries its code, a rejected JSON reply carries its own diagnosis (`empty reply`, `prose without a JSON object`, `object without a payload key`, `truncated at the output cap`, `reply stopped by the content filter`, `malformed JSON (...)`) and logs the rejected text so the event replays from `Bot.log`. `finish_reason` separates a cap-truncated reply from a model-authored broken JSON; a reply that only arrives after a retry leaves one INFO line.
- In trading loops the only sleeper is `_interruptible_sleep`; never blocking `time.sleep` in async code.

### 10.7 Performance

- Optimise only against measured evidence, never at the cost of readability: a clear 10% win beats an opaque 15% win.
- Keep an optimisation self-contained (well under 50 lines), behaviour-preserving and safe under the event loop and threads.
- Ask before adding a dependency, changing queue sizes or thread boundaries, touching the core loop (`src/app.py`, `start.py`), or changing ChromaDB schemas or trade-memory ranking logic.
- Bumping an existing pin is allowed with the full suite, `ruff` and `pyright` green in the same change; the venv version and the `requirements.txt` line move together, and a deliberate hold keeps a comment naming the conflict (`CONTRIBUTING.md`, "Dependency Changes").
- No embedding model is installed or loaded. The brain stores documents and metadata in ChromaDB with a placeholder vector for write compatibility, never queries vectors, and ranks experiences by declared conditions; do not reintroduce `torch`, `sentence-transformers`, ONNX or BGE weights.

### 10.8 Dead code and deletion

- A refactor is replacement surgery, not additive patching: the superseded function, method, class, alias, guard, endpoint, cache prefix, CSS rule or DOM id goes in the same change. Git history is the archive.
- No deprecation provenance: no `DeprecationWarning`/`PendingDeprecationWarning`, no `@deprecated`, no `_v2`, `_new`, `legacy_*`, `old_*`, `*_compat` or compatibility alias for our own retired code. An explicit testable migration runs outside startup (§4.2). Boundary normalisation without writing back (accepting `strength_4h` from an external producer as `strength_primary` in memory) is not a migration and holds a test.
- Net-negative production diff: a refactor or retirement states its budget in the prompt and proves it with `python scripts/check_net_diff.py --base origin/master --head HEAD --require-negative --quota -150`. Tests and docs may grow; the production surface may not. A pure move is reported as RELOCATED.
- Zero references means mandatory deletion: `python scripts/check_dead_symbols.py --symbol <name>` lists every AST reference. A symbol referenced only by its own test or double is test-only, not live — delete both, or record it in `ALLOWLIST` only for a documented public entry point or test seam. "Kept for a future wave" is not a reason.
- Retire a feature in one change across four surfaces: implementation and call sites; its tests, doubles and fixtures; a data accessor that existed only for it; every claim surface (README, docs, dashboard copy, AGENTS, skills).
- The gate is not the review: `ruff` F401/F811/F841 and `scripts/check_dead_symbols.py` cannot see a dead branch kept alive by a dynamic string, a framework callback or a JS/CSS orphan. Review those and document the exception instead of adding a shim.
- The decision wire format (signal names, payload fields) is a contract: never change it silently.

## 11. Security

- Secrets come from OS environment variables (recommended) or the gitignored `keys.env`: never in `.py`, never in a log. Never log credentials, private keys or full secret payloads; provider clients redact error text through `_sanitize_error_message()` (`src/platforms/ai_providers/base.py`). The public console is a boundary: `LogRedactor` masks every line before it reaches the live stream, the replay ring, `ConsoleBuffer` or a day page; gate `tests/domain_infra/test_console_secrets.py`.
- Any `eval` / `exec` / `subprocess(shell=True)` / `os.system` / `pickle.loads` / `yaml.load` in `src/` is CRITICAL until proven otherwise.
- Validate input with FastAPI/Pydantic models (`Field`, `Path`, `Query`), not hand-parsed dicts; never leak sensitive data in an error.
- Use the established patterns: DOMPurify for every dynamic HTML string.
- `/admin/` is the settings desk: `GET /api/settings/status` and its docs are public; config/keys reads and every write need loopback or a network in `[dashboard] trusted_networks` (default: loopback only; checked against client IP, every forwarded hop, `Host` and same-origin `Origin`/`Referer`, with `CF-Connecting-IP` and public `X-Forwarded-For` rejected). No login, session or cookie.
- The settings desk never returns a secret value, logs only key names, writes atomically behind an etag conflict check, preserves INI comments/order/line endings, and validates the whole candidate set with `Config(config_paths=...)` before any write.
- A security change is done only when you have exercised the attack vector and shown it fails; report severity, location, impact, fix and proof.
- Any change to the settings-desk guard is a security change: exercise loopback, WireGuard peer, configured trusted network, LAN, tunnel header, `Host` and `Origin` paths before reporting done.

## 12. Workflow and gates

1. Reproduce before fixing: a bug you cannot reproduce is a bug you cannot verify.
2. One change, one purpose. Always: fix without refactoring, behaviour identical beyond the stated fix. A refactor or retirement is the opposite exception — it removes the superseded implementation in the same change and its production diff is net-negative (§10.8).
3. Fast gate first: `py_compile` the touched files, `ruff check src scripts start.py`, `python -c "import start"`, `python scripts/check_loose_helpers.py`, `check_config_contract.py`, `check_hardcoded_timeframes.py`, `check_dead_symbols.py`, `check_comment_policy.py`, `check_line_length.py`, then the targeted `pytest tests/<file> -x -q -n0` (the suite default is half the logical cores, capped by free RAM in `tests/conftest.py`).
4. Full gate before claiming done: `pytest tests/ -q` with 0 failures and 0 skips, `pyright src start.py` with no new errors. A refactor or retirement also runs `python scripts/check_net_diff.py --base origin/master --head HEAD --require-negative` and quotes the net.
5. Test isolation: a double never defaults to a live state file, a live journal path (`data/markets/<market_id>/trading/*.jsonl`, legacy `data/trading/*.jsonl`) or a live brain database; point it at a temp directory.
6. A bug fix ships with a regression test in the existing file for that module, not a new one.
7. Read the diff after every edit: a patch that matched the wrong anchor relocates or truncates code silently.
8. Never commit or push without explicit consent. Run the suite first; commit only with 0 failures.
9. Never touch CI configuration unless asked. A gate named in §12.1 belongs to the change that adds its rule; unrelated CI changes do not.
10. Documentation drift: after a rename run `python scripts/check_agents_md.py`; after a ledger-shape change run `python scripts/results_report.py` and update the README Results section; after a benchmark-visible field change run `python scripts/replay_bench.py --write` and commit its outputs.

### 12.1 Enforcement map

Every mechanically provable rule names its gate, so an omission fails a command instead of a review.

| Rule | Gate |
|---|---|
| Loader keys, template, ini and docs agree | `python scripts/check_config_contract.py` |
| No timeframe literal outside its definition | `python scripts/check_hardcoded_timeframes.py` |
| A configured value reaches every consumer | `pytest tests/domain_infra/test_config_propagation.py` |
| The response contract names only the configured frame | `pytest tests/domain_infra/test_config_propagation.py -k response_contract` |
| The prompt's position cap is the effective one | `pytest tests/domain_infra/test_config_propagation.py -k sizing_cap` |
| The prompt has no second threshold-defaults definition | `pytest tests/domain_brain/test_prompt_template.py -k thresholds_match_the_brain_defaults` |
| A private helper lives in the class that calls it | `python scripts/check_loose_helpers.py` |
| Decision wire format unchanged | `pytest tests/domain_brain/test_decision_contract.py` |
| Paths quoted in AGENTS or reader docs exist | `python scripts/check_agents_md.py` |
| Public copy carries no first person or biography | `pytest tests/domain_infra/test_public_copy.py` |
| The prompt supplies measured level distances and payoff scenarios with reference probabilities | `pytest tests/domain_rag_indicators/test_formatters.py -k 'reference_payoff or windows_name_the_candle_count or higher_timeframe_lines_carry_zones'` and `pytest tests/domain_brain/test_prompt_template.py -k model_visible_prompt_carries_no_ev_calculation_instruction` |
| The response template separates sourced levels and projections | `pytest tests/domain_brain/test_prompt_template.py -k tables_and_hold_semantics` |
| The pattern-quality factor the brain learns is the computed one | `pytest tests/domain_rag_indicators/test_indicators_and_patterns.py -k factor_the_brain_learns` |
| A warning rule is validated by a loss and re-store keeps its evidence | `pytest tests/domain_brain/test_vector_memory.py -k "corrective or restoring_a_rule"` |
| A dashboard KPI reads the uncapped source the other tab uses | `pytest tests/domain_infra/test_dashboard_brain.py -k "rule_count or overview_rule_count"` |
| The dashboard shell fetches market data or opens a market socket instead of the root WS | `pytest tests/domain_infra/test_dashboard_markets.py -k uses_one_root_stream_and_no_client_data_fetch` |
| A non-Trading tab has no market selector | `pytest tests/domain_infra/test_dashboard_brain.py -k market_switcher_is_shared` |
| A root WS connect omits the pushed portfolio or view | `pytest tests/domain_infra/test_dashboard_brain.py -k websocket_sends_the_pushed_dashboard_state_on_connect` |
| A market change does not rebuild the active tab view | `pytest tests/domain_infra/test_dashboard_brain.py -k websocket_rebuilds_the_view_on_select` |
| A price update does not refresh the pushed portfolio | `pytest tests/domain_infra/test_dashboard_portfolio.py -k price_publish_pushes_updated_portfolio` |
| The position loop buys a REST ticker while a fresh trade print exists | `pytest tests/domain_trading/test_guards_and_exits.py -k "trade_print or rest_ticker"` |
| A `@retry_*` body swallows every exception | `pytest tests/domain_infra/test_notifiers.py -k swallows_every_exception` |
| A memory match flag disagrees with the condition-match score | `pytest tests/domain_brain/test_vector_memory.py -k flags_agree` |
| A second instance is restarted by the launcher as a crash | `pytest tests/domain_infra/test_platform_utils.py -k second_instance` |
| A superseded symbol is left behind | `python scripts/check_dead_symbols.py` |
| A symbol is kept alive only by its own test | `python scripts/check_dead_symbols.py` (test-only category) |
| A deprecation shim replaces a deletion | `python scripts/check_dead_symbols.py` (compatibility category) |
| A refactor pull request is additive | `python scripts/check_net_diff.py --labels refactor` |
| A retired feature keeps tests, doubles or fixtures | full suite + `python scripts/check_dead_symbols.py` |
| A comment, docstring or bare string returns | `python scripts/check_comment_policy.py` |
| A code line exceeds 120 characters | `python scripts/check_line_length.py` |
| A parameter is declared and never read | `ruff check src scripts start.py` (`ARG` rules) |
| A `# type: ignore` suppresses nothing | `pyright src start.py` (`reportUnnecessaryTypeIgnoreComment` in the tracked `pyrightconfig.json`) |
| A fresh entry suppresses itself | `pytest tests/domain_infra/test_app_runtime.py -k not_suppressed` |
| An entry signal escapes the duplicate or rollback set | `pytest tests/domain_infra/test_app_runtime.py -k every_entry_signal` |
| A phantom rollback becomes a statistic or a learned trade | `pytest tests/domain_trading/test_position_reconciliation.py -k phantom_close` |
| A booked exit report is lost on restart | `pytest tests/domain_trading/test_bookkeeping_authority.py -k booked_exit_report` |
| The deletion policy or its gate is removed | `pytest tests/domain_infra/test_deletion_policy.py` |
| The settings desk is reachable outside loopback or configured trusted networks | `pytest tests/domain_infra/test_dashboard_settings.py -k "wireguard or trusted or forbidden or loopback"` |
| A secret value reaches a settings response or log | `pytest tests/domain_infra/test_settings_editor.py -k "never_returns or stays_out"` |
| A secret value reaches the public console | `pytest tests/domain_infra/test_console_secrets.py` |
| The console serves log data over HTTP or reads a client path | `pytest tests/domain_infra/test_dashboard_console.py -k "no_http_route or never_a_path"` |
| The committed benchmark or README block drifts from a rerun | `python scripts/replay_bench.py --check` |
| A market loop failure is swallowed or a reload leaves a market running | `pytest tests/domain_infra/test_multi_market_composition.py -k "failing_market or single_market_failure or accepted_reload or reload_key"` |
| Two markets on one exchange open two CCXT clients | `pytest tests/domain_infra/test_platform_utils.py -k "single_client or after_shutdown"` |
| A settings save or reload is accepted that would make startup refuse | `pytest tests/domain_infra/test_dashboard_settings.py -k "market_guard or plain_setting"` and `pytest tests/domain_infra/test_multi_market_composition.py -k whole_target` |
| Several markets share one intent journal | `pytest tests/domain_infra/test_market_table.py -k intent_journal` |
| A report labels or nets one market with another's data | `pytest tests/domain_infra/test_ledger_facts.py tests/domain_infra/test_snapshot_results.py tests/domain_infra/test_publish_public_numbers.py -k "market or another"` |
| A market sizes from its own paper capital or drops a peer's P&L | `pytest tests/domain_infra/test_multi_market_composition.py tests/domain_trading/test_shared_capital_account.py -k "shared or account or separate_state"` |
| A new entry escapes the portfolio risk limits or a guard rejection is missing from blocked feedback | `pytest tests/domain_trading/test_portfolio_risk.py` and `pytest tests/domain_brain/test_vector_memory.py -k guard_rejection` |
| A learned rule ignores shadow mode, scope or evidence type | `pytest tests/domain_trading/test_learned_rule_filter.py` |
| A lesson outside the TTL, from a duplicate verdict or with stale conditions reaches the prompt | `pytest tests/domain_brain/test_post_mortem_conditions.py` |
| The decision summary shows a withheld rule as the top rule | `pytest tests/domain_infra/test_dashboard_brain.py -k decision_summary_top_rule` |
| Existing post-mortem databases are altered without the explicit migration script | `pytest tests/domain_infra/test_post_mortem_migration.py` |
| The raw OHLCV tables exceed their prompt caps | `pytest tests/domain_rag_indicators/test_ohlcv_formatter.py -k "60 or 26"` |

A "the agent forgot X" bug adds a row here and the gate that would have caught it, in the same change.

## 13. Package map

Read the file for your area before editing it; when a rule is missing there, add it there rather than growing this file.

| Area | File |
|---|---|
| Cross-cutting `src/` contracts (parsing, config, utils, notifiers, platforms, logger, composition, mcp_tools) | [`src/AGENTS.md`](./src/AGENTS.md) |
| Brain, strategy, monitors, position management | [`src/trading/AGENTS.md`](./src/trading/AGENTS.md) |
| Guard chain, fail-closed policy | [`src/trading/guards/AGENTS.md`](./src/trading/guards/AGENTS.md) |
| Data collection, indicators, prompts, chart rendering | [`src/analyzer/AGENTS.md`](./src/analyzer/AGENTS.md) |
| Numba indicator library | [`src/indicators/AGENTS.md`](./src/indicators/AGENTS.md) |
| Risk, persistence, SQLite history, providers | [`src/managers/AGENTS.md`](./src/managers/AGENTS.md) |
| News ingestion, retrieval, priorities | [`src/rag/AGENTS.md`](./src/rag/AGENTS.md) |
| FastAPI app, routers, static UI | [`src/dashboard/AGENTS.md`](./src/dashboard/AGENTS.md) |
