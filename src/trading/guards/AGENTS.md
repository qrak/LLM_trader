# AGENTS.md — Trading guards

Scope `src/trading/guards/`. Root [`AGENTS.md`](../../../AGENTS.md) is canonical.

Two guards behind a chain of responsibility, fail-fast: `GuardPipeline` (`pipeline.py`) runs `evaluate(intent, capital=…, config=…)` in order, returns `list[GuardResult]` for the guards evaluated, and short-circuits on the first failure. All must pass or the order is blocked; the caller (`PositionManagementMixin._reject_intent`) logs the reasons, moves the intent to `REJECTED` and records the rejection through `VectorMemoryService.store_guard_rejection()`. `GuardResult` is immutable, `GuardProtocol` is structural (no base class), and a guard stays stateless — logging and storage belong to the caller.

- `ConfiguredSymbolGuard` (`configured_symbol.py`): the signal must reference `config.CRYPTO_PAIR`; anything else is blocked with "does not match configured trading pair".
- `MaxPositionSizeGuard` (`max_position_size.py`): reads `MAX_POSITION_SIZE` (default 0.10) and requires it positive and finite. A positive finite requested `position_size` must be ≤ that cap. A missing, non-finite or non-positive requested size passes through so `RiskManager` applies fallback sizing; an invalid `MAX_POSITION_SIZE` fails closed.

## Friction boundary

Guard-pipeline failures are audit-recorded by the caller before risk calculation and never call vector memory directly. `VectorMemoryService.store_blocked_trade(...)` is written by true entry rejections (R/R minimum, premature SL-tightening and similar frictions); `store_guard_rejection(...)` records GuardPipeline, `PortfolioRiskPolicy` and `LearnedRuleFilter` blocks. An accepted entry whose TP was clipped by `TakeProfitPolicy` is an adjustment on the position, not a blocked trade. `BrainContextProvider.get_context()` then feeds the last 5 rejection records (≤168 h) with guard type and reason into the prompt; the current account loss-streak state is rendered separately and account-guard/TP-cap history is filtered out of that feedback.

Config (`config/trading.ini`): `max_position_size` 0.10 — the cap for explicit **and** fallback sizing — the pair and frame come from the market row the strategy is bound to (`crypto_pairs`/`timeframes`). Guards stay declarative: reviewable without reading trading code.
