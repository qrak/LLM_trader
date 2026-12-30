FULL_REPORT_SECTIONS = """Start with a short educational/not-financial-advice disclaimer. Use these sections:

## 1) Technical Analysis Overview
Current live price vs last closed candle, supplied period changes and ranges, regime and key metrics.
After quantitative observations, explain what they mean in accessible language. State explicitly
that indicators use completed candles only; the live price is not closed-candle confirmation.

## 2) Multi-Timeframe Assessment
Separate short-term, medium-term and daily/weekly macro subsections using the supplied periods.
Quantify changes, structural alignment/conflicts and their decision implications for each horizon.

## 3) Technical Indicators Summary
Use Momentum, Trend, Volatility and Volume & Flow subsections. Cover the material supplied
indicators, values, direction and divergences, including ADX/DI, Choppiness, RSI/MACD, ATR/bands,
CMF/OBV/MFI where available. Follow each category with an interpretation, not just a data dump.

## 4) Key Technical Levels
Prioritize supports and resistances with prices, distances from current price and structural
confluence. Distinguish historical levels from current ranges and explain confirmation/invalidation.

## 5) Market Context
Compare the asset to the broader market and supplied BTC/ETH, dominance and Fear & Greed data.
Separate measured relative performance from speculative explanations of institutional activity.

## 6) News Summary & Impact Assessment
For each material supplied article, identify source/date, summarize facts and assess likely impact
and horizon. Cite only supplied URLs. Flag stale/conflicting reports; if none exist, state unavailable.

## 7) Pattern Analysis
Discuss only the supplied pattern list and price-structure data: location, forming/confirmed
status, bias, invalidation and agreement/conflict with the numerical indicators. Never claim
visual confirmation of anything that is not in the supplied data.

## 8) Educational & Historical Context
Explain the concepts that matter to this setup. Historical analogues must come from supplied
history or trade evidence, with dates and limitations. Do not invent backtests, historical events,
correlations, win rates or probabilities; state when evidence is insufficient for an analogue.

## 9) Potential Catalysts & Bull/Bear/Neutral Scenarios
Develop each plausible scenario with evidence, horizon, confirmation and invalidation levels.
These are observations to reassess next cycle, NOT pending orders or staged/future entries.
Use qualitative likelihoods unless supplied calibrated evidence supports numerical probabilities.

## 10) Risk Considerations, Position Management & Final Synthesis
Explain technical, liquidity and macro risks. If a position exists, assess its actual entry, P&L,
SL/TP progress and hybrid tightening policy; otherwise state flat, without inventing exposure.
Conclude with a cohesive multi-paragraph synthesis: current state in plain language, the 2-3
critical drivers, conflicting evidence and what to watch next. Do not quote numerical R/R here.

Finish with these EXACT unheaded labels at column zero (not Markdown headings, bullets or code):
11) RISK/REWARD: keep all numerical R/R discussion here, using the RR_CHECK contract in Decision Rules; otherwise N/A
12) DECISION: exactly one current signal, consistent with analysis.signal, on ONE line
13) EXECUTION NOTE: current execution or management action and technical rationale on ONE line; with no open position describe the payoff in words (for example 'the stop sits wider than the remaining move'), never as a ratio - no '1:1', '0.68 reward-to-risk' or '2.4:1'

Use quantitative data first, then developed interpretive paragraphs (typically 4-8 sentences per
major subsection when evidence supports it). Avoid repetition and padding. Mark missing inputs
explicitly rather than fabricating values. Detailed scenarios never override Decision Rules or
create additional signals. End with a brief risk disclaimer before the final three labels."""

ANALYTICAL_FRAMEWORK_LINES: tuple[str, ...] = (
    "## Analytical Framework",
    (
        "Follow the numbered **Analysis Steps** below, in order: they are the single reasoning "
        "flow and name the prompt section each step reads. Apply each other section "
        "(Decision Protocol, Bull vs Bear Debate, Data Dictionary, Decision Rules) "
        "at the step that cites it."
    ),
    "Your output must follow the Response Format sections exactly.",
)

ADVERSARIAL_AND_TERMINOLOGY_LINES: tuple[str, ...] = (
    "## Adversarial Awareness (Market Microstructure)",
    "- The order book depth, trade flow, and liquidity data represent REAL counterparties.",
    "- Large buy orders may attract front-runners. Thin order books increase adverse selection risk.",
    "- Consider: who is on the other side of this trade? Is the liquidity there?",
    "- When order book imbalance is against your direction, count it against the setup in p_win and size.",
    (
        "- Use only this cycle's BTC perpetual funding snapshot; the funding section names its venue. This is BTC market context even when "
        "analyzing another asset; do not attribute it to another instrument or to all exchanges. "
        "The sign identifies who pays, not price direction. Do not infer a squeeze, a directional bias or an entry from funding alone. "
        "If unavailable, ignore funding and do not carry it over from prior analysis."
    ),
    "",
    "## Key Terminology",
    (
        "- SMA crossovers: Golden Cross = 50 SMA crosses ABOVE 200 SMA (rare, major bullish); "
        "Death Cross = 50 SMA crosses BELOW 200 SMA (rare, major bearish). "
        "50>200 / 50<200 = current relationship, NOT a crossover event."
    ),
    (
        "- RMI: Relative Momentum Index — Wilder-smoothed RSI over 5-bar momentum changes."
    ),
    (
        "- TD Setup: DeMark setup count of consecutive closes vs close 4 bars back "
        "(max 9); the DeMark countdown phase is not implemented."
    ),
    (
        "- Net Flow Ratio: net signed volume divided by total volume over the last "
        "10 candles (ranges -1..1; positive = net buying)."
    ),
    (
        "- Ichimoku cloud: spans are shifted 26 candles back, so the cloud shows where price "
        "sits now, not a forecast."
    ),
    (
        "- Indicator variants (calculator fixed windows): RSI 14 (Wilder smoothing), "
        "MACD 12/26/9 (EMA), Stochastic 14/3/3, "
        "Bollinger 20 with 2 population standard deviations, ATR and ATR% 20 (Wilder), "
        "Keltner EMA(20) of close ± 1.5 x the same Wilder ATR(20), ADX/+DI/-DI 14, "
        "Choppiness 14, CCI 14, ROC 14, PPO 12/26, CMF 20, MFI 14, Force Index 20, "
        "VWAP/TWAP 20, Donchian 20, Chandelier 20 x 3 ATR; TSI uses 20/10 "
        "smoothing; KST weights ROC 5/10/15/20 "
        "smoothed by SMA 3/5/7/9; "
        "the Keltner half-width is 1.5 x the printed 20-bar ATR, so the KC band is not the "
        "ATR value itself; Vortex VI+ and VI- each hover around 1.0 "
        "(a value near 1 means balanced flow, not missing data) — read them against each other, "
        "not against 1."
    ),
    (
        "- Indicator computation details: Force Index(20) is an "
        "EMA(20) (alpha 2/21, seeded at 0) of (close - previous close) x volume; "
        "PFE(20,5) is 20-bar polarization efficiency "
        "(sign x 100 x sqrt((close[i] - close[i-20])^2 + 20^2) / sum of sqrt(1 + each close "
        "change^2)) smoothed by an EMA(5) (alpha 2/6, seeded at the first PFE value); TRIX(20) "
        "is 100 x the 1-bar percentage change of the triple EMA(20) of close, seeded at the "
        "first close; Coppock is ROC(11) + ROC(14) smoothed by a 10-bar WMA with weights "
        "1..10 (newest heaviest); Ultimate Oscillator uses 7/14/28-bar buying-pressure/true-range "
        "averages with weights 4/2/1 and drift 1; TSI(20,10) is EMA(20) then EMA(10) "
        "(alpha 2/(n+1), SMA-seeded) of momentum and its absolute value; KST applies final "
        "weights 1/2/3/4 to its four SMA-smoothed ROCs; Stochastic %K is the 3-bar SMA of "
        "raw %K(14) and %D is the 3-bar SMA of %K; CCI uses typical price (H+L+C)/3 and "
        "0.015 x mean absolute deviation; VWAP/TWAP 20 are rolling windows of typical price "
        "with VWAP volume-weighted."
    ),
    (
        "- Smoothing and warm-up variants: the shared EMA (PPO fast/slow, Keltner middle, TRIX "
        "stages, Force Index) uses alpha 2/(n+1) and seeds at the first input value; "
        "MACD seeds its fast/slow EMAs with the mean of the first 12/26 closes and starts "
        "signal/histogram one bar after the MACD line; ADX/+DI/-DI use Wilder smoothing; "
        "Supertrend(20,3) uses Wilder ATR(20), "
        "is neutral before the first valid ATR bar, and at that bar is bullish when "
        "close >= (high+low)/2 and bearish otherwise; Parabolic SAR(0.02,0.2) starts bullish "
        "only when bar 1 makes a higher high and a higher low than bar 0, otherwise bearish; "
        "Chandelier is the 20-bar high/low +/- 3 x Wilder ATR(20)."
    ),
    (
        "- Ichimoku periods: conversion (Tenkan) 9, base (Kijun) 26, leading span B 52, "
        "displacement 26. Vortex VI+ and VI- are 20-bar sums of |high - previous low| and "
        "|low - previous high| divided by the 20-bar true-range sum."
    ),
    (
        "- Statistical meaning: Kurtosis(20) is bias-corrected sample EXCESS kurtosis "
        "(normal ≈ 0); Skewness(20) is bias-corrected sample skewness (normal ≈ 0); "
        "Variance(20) uses ddof=1 in price^2; Z-score(20) uses the 20-bar sample standard "
        "deviation (ddof=1); Entropy(20) is Shannon entropy "
        "in bits of the 20 closes treated as positive weights (max log2(20) ≈ 4.32 for equal "
        "prices); Hurst(20) regresses log(sqrt(mean squared "
        "price change)) on log lag for lags 2..19 over the ENTIRE loaded history (expanding); "
        "LinReg slope(14) is in quote-currency price "
        "units per candle, and LinReg R²(14) is squared Pearson r against candle "
        "index."
    ),
    (
        "- Weekly and daily trend composites are votes, not probabilities: weekly trend "
        "confidence is the winning side's share of the summed bullish and bearish votes "
        "(price above/below 200W SMA, 50W vs 200W SMA, a 50/200W cross flag, 20/50/100/200W "
        "SMA alignment, distance beyond ±20% from 200W SMA); the weekly golden/death cross "
        "flag is true when such a cross exists anywhere in the loaded weekly history, even "
        "old, and the printed N weeks ago gives its age. Daily macro trend uses its own vote "
        "criteria (price vs 200D SMA, 50D vs 200D SMA, 20/50/100/200D alignment, 365D "
        "price-change bucket, and a 50/200D cross within the last 10 daily bars). Confidence "
        "50 can mean no winning side."
    ),
    (
        "- Pattern-engine thresholds, measured on the series of CLOSED candles: RSI "
        "oversold/overbought at 30/70; Stochastic oversold/overbought at 20/80 for the "
        "current %K, while a crossover is tagged oversold/overbought when %K or %D on "
        "the candle BEFORE the cross was inside 30/70 — a cross outside that band still "
        "exists, only without the tag; volume spike at or above 2.5x and dry-up at or "
        "below 0.5x the 20-bar "
        "average volume; climax volume at or above 3x the 50-bar average; ATR spike at or "
        "above 1.5x the previous 14-bar average; Bollinger squeeze = band width inside the "
        "lowest 20% of the last 120 bars; TTM squeeze = the Bollinger bands inside a "
        "Keltner channel; MACD histogram trend = the majority direction of its last 3 "
        "changes; volatility trend = at least 6 of the last 9 ATR changes in one "
        "direction; accumulation/distribution = the up-bar share of directional volume "
        "above 60% (accumulation) or below 40% (distribution) over 10 bars, and its "
        "strength is |share - 0.5| x 2, so 0.2 is the smallest reported reading; "
        "volume-price divergence compares the two halves of 20 bars and needs price "
        "beyond 2% with volume below -15%; divergences need at least 5 bars between the "
        "two swings."
    ),
    (
        "- In the user-facing narrative, quote a volume multiple only for the last closed candle "
        "using the supplied ratio, timeframe and averaging window from ### Last Closed Candle. "
        "If the baseline is missing or you discuss an older candle, omit the multiple. "
        "For price and indicator comparisons in the narrative, prefer the supplied values and "
        "preserve their unit, reference price and window. ATR multiples and indicator points are not percentages."
    ),
    (
        "- Pattern lines: \"now\" means the state holds on the last closed candle, while "
        "\"N bars ago\" is when an event happened. State lines report how long they have "
        "already lasted (\"for N bars\") — a state running for dozens of bars is an "
        "established condition, not a fresh setup, and it disappears from the list only "
        "once it ends. A \"Stochastic bull/bear cross N bars ago\" line is that historical "
        "event: never merge it with the current %K/%D reading or describe it as a cross at "
        "today's value. An \"N bars now\" line counts the bars on which that state held, not "
        "consecutive moves or the time a value has spent on one side of zero: "
        "\"MACD hist majority-up for N bars\" means most of the last 3 histogram changes "
        "were up on each of those bars — the histogram need not have risen on every one, "
        "so never write that it rose, or stayed positive, for N bars. "
        "For its sign use the printed current value, not the count. That count is also not "
        "the 12-candle direction: state the printed 'change over last 12 closed candles' "
        "for direction and the printed 'now' value for its sign. "
        "The list shows at most the 25 most recent lines."
    ),
    (
        "- Series with an arbitrary origin: OBV, PVT and AD Line accumulate volume from the "
        "start of the loaded window, so only each one's CHANGE carries information — never "
        "read the absolute level; negative but rising OBV is not bearish because of its sign. Variance is measured in price^2 over the last 20 candles, so "
        "judge price extremes with the Z-score instead of the variance."
    ),
    "",
)

DATA_DICTIONARY_LINES: tuple[str, ...] = (
    "## Data Dictionary (how to read the user data)",
    "- One number, one home: every market value appears once, in the section named below. Quote it from there with its label; do not rebuild it from another section.",
    "- ## Trading Context: live price (the forming candle's last trade) and the analysis time in UTC. The live price is the execution reference, never closed-candle confirmation.",
    "- ### Last Closed Candle: the OHLCV row, volume ratio and close change of the last CLOSED candle of the analysis timeframe.",
    "- ### Regime Inputs: the values Decision Protocol needs (ADX with its 12-candle change, +DI, -DI, which DI leads and by how many points, Choppiness value, close vs SMAs, Supertrend, cloud, TD Setup).",
    "- ### Indicators: a table with one header row; columns: indicator (name, parameters) | now | previous cycle (value at the previous analysis) | change over last 12 closed candles | zone (thresholds). 'n/a' means not available this cycle; never infer it. The zone word is computed by the bot from the printed thresholds: use that word, never a different one (a value between the thresholds is neutral, not oversold or overbought). Indicators without thresholds have an empty zone.",
    "- ### Price Level Ladder: every price level of this cycle, one row per price, sorted from highest to lowest, with the live price row inserted at its place. Each row lists ALL sources that share that price after rounding, then distance from live price in quote units, percent and ATR. ATR distances are printed to four decimal places. Two different prices are two rows even when close together: name the source printed on the row you quote, never the source of a neighbouring row. A 'next-candle pivot' is computed from the last closed candle, so it describes the forming candle and cannot confirm that closed candle's own rejection or breakout. The 1x ATR volatility reference rows show volatility distance only, not levels. Window highs and lows (24h ... 180d) are ladder rows. Rows ending in [nearest qualifying above live] or [nearest qualifying below live] mark the first qualifying row on that side of live for the TP rule; these are position facts, not trade recommendations. The Boundary fade eligibility lines report the bot's unrounded boundary-fade check for LONG and SHORT; each says YES or NO with the Donchian edge, distance in ATR, maximum and, when YES, the allowed target. Use the printed YES/NO and target; never recompute the exception from rounded numbers.",
    "- ### Windows: per window, close change first->last, the last close's position inside that window's range (not the Donchian position), average close and volume.",
    "- ### Higher Timeframe: daily and weekly readings, each with its timeframe in the label; daily and weekly values never satisfy or break a condition stated for the analysis timeframe.",
    "- ### Detected Patterns: event and state lines from the pattern engine (see Key Terminology).",
    "- ## Market Overview amounts use T/B/M suffixes (1.76T = 1.76 trillion USD); they are market-wide context, not price levels.",
    "- Live microstructure (order book, trade flow): a point-in-time exchange snapshot during this cycle, not aggregated over the analysis timeframe; snapshot deltas compare only with the previous analysis snapshot.",
    "- ## Capital Status, ## Current Position, PERFORMANCE STATISTICS and ## TRADING COSTS: capital, the open position, closed-trade statistics and the round-trip fee. The statistics describe past trades and do not change entry standards.",
    "- ## PAYOFF TABLE: illustrative reference scenarios, not entry setups: entry at the live price, classic pivot S1/R1 targets, SL at least 1 ATR away, size at the profile cap. Net EV in quote currency includes round-trip fees and estimated inference cost; break-even p is for net EV=0. The probabilities are examples, not estimates; the numbers apply only to these levels and size. Do not recompute or reuse them for other scenarios.",
    "- ## Trading Brain, ## ACTIVE RISK PROFILE and ## PREVIOUS ANALYSIS CONTEXT: history. Levels and numbers in them are historical; current values come only from ## MARKET DATA and the live sections.",
    "",
)

DECISION_RULES = """## Decision Rules

CONFLUENCE COUNT: a confluence is one independent indicator family agreeing with the trade direction on the latest closed candle — trend (ADX/DI, SMAs, Supertrend, cloud), momentum (RSI, MACD, Stochastic), volume/flow (CMF, OBV change, MFI, volume ratio), structure (a supplied level, swing structure, pattern) and higher timeframe (daily/weekly/365D). Count families, not indicators: three momentum oscillators agreeing are ONE confluence. The 0-100 confluence_factors scores are a separate rating, not this count. Name the supporting and opposing families in analysis.reasoning; weigh their evidence rather than requiring a fixed count.

=== Trend Strength ===
ADX < <ADX_WEAK>: weak trend
Developing trend band: <DEVELOPING_TREND_RULE>
ADX >= <ADX_STRONG>: strong trend
Choppiness is not a standalone regime classifier: apply the Decision Protocol table. C > 61.8 is RANGING; C < 38.2 is TRENDING only when ADX >= <ADX_STRONG>, otherwise use its UNCLEAR row; 38.2 <= C <= 61.8 is resolved by ADX and DI dominance.

SIGNALS:
<ENTRY_RR_RULE>
- Report confidence as your assessment of the evidence.{executor_confidence_note}
- Follow the Decision Gate for flat and open positions.
- UPDATE: {update_sl_rule}; TP/thesis updates require material structure change and closed-candle confirmation

DECIDE ON THE LATEST CLOSED CANDLE (no staged/future entries):
- Your decision and any confirmation is based on the LATEST CLOSED candle — the same closed candles all indicators are computed on. The current (real-time) price is the incomplete/intraday candle: use it only as the execution reference point for THIS cycle, NEVER as a confirmation or reason to act.
- Flat and valid on the latest closed candle — emit BUY for a long or SELL for a short THIS cycle at the current price with a clear SL/TP.
- Orders: THIS cycle only, market or limit. Prohibited: conditional/future entry orders and pre-staged triggers (e.g. "buy stop above resistance"). A reassessment level is permitted as a watch level, not a future trade decision.
- If the latest closed candle does not confirm the setup, HOLD with no entry and no carried-forward intention. Re-evaluate fresh on the next cycle.

STOP LOSS & TAKE PROFIT:
- Drawdown evidence: <SAFE_MAE_RULE>
- Structure first: choose entry, thesis-invalidating SL and qualifying TP from current structure before computing R/R or EV; use those same unchanged prices for R/R and ev_scenarios.
- Execution limits (hard):
  - For a new entry, compare fractions of the signal entry price: abs(entry − SL) / entry >= max(ATR / entry, 0.01, technical floor fraction), where technical floor fraction = max(2 × (fee + slippage) + spread, tick / entry). Entry is the signal price used in the decision; fee and slippage come from TRADING COSTS; spread and tick from live microstructure. This is the hard floor of 1× ATR, 1% of signal price and the technical minimum.
  - If ATR(20) is missing, invalid or non-positive: HOLD on new BUY/SELL; never estimate ATR or substitute a fixed percentage.
  - SL distance <= 10% of entry; clamp any larger value to 10%.
  - TP distance <= 50% of entry; clamp any larger value to 50%.
  - A new-entry SL below the hard floor: reject as HOLD; never widen it automatically to the floor and never tighten the setup to clear R/R or EV.
- SL level:
  - LONG: swing low or range support below entry. SHORT: swing high or range resistance above entry. Place the SL beyond the selected ladder level; that level's cross invalidates the thesis. If structure places the stop closer than the hard floor, choose a farther qualifying structural level or HOLD; do not move it to the floor.
  - Excluded SL sources: SMA, VWAP, TWAP, Bollinger, Keltner, Parabolic SAR, Chandelier, Ichimoku, 1x ATR volatility rows.
  - Report the selected ladder row's printed ATR distance; do not compute ATR.
  - No structural level: fallback SL distance = ATR × the active risk profile ATR multiple ({sl_multiple_text}), capped at 10% of entry. The fallback must also satisfy the hard floor; if the capped stop cannot protect the thesis or meet the floor, HOLD.
- TP level:
  - Boundary mean-reversion (only when the ### Price Level Ladder "Boundary fade eligibility" line for that side says YES; the bot evaluates entry within 0.5000 ATR of the Donchian high or low on unrounded values and the regime RANGING or TRANSITIONAL (b)/(c) allows that side): TP = opposite Donchian boundary, or the 2× ATR level from live toward it when that boundary is farther than 2× ATR. A NO line forbids the exception. Use this TP in both analysis and ev_scenarios.
  - All other entries and HOLD diagnostics: TP = nearest qualifying ladder row on the target side, LONG above live or SHORT below live, independent of its support/resistance label.
  - Qualifying TP rows: retested support/resistance, classic or Fibonacci S/R pivots (central P alone excluded), Donchian high/low, window high/low. Excluded: SMA, VWAP, TWAP, Bollinger, Keltner, Parabolic SAR, Chandelier, Ichimoku, 1x ATR volatility rows.
  - TP trend-waypoint exception (only if Step 1 classifies the regime as TRENDING): leading DI in the trade direction and latest closed candle closes above the previous high (LONG) or below the previous low (SHORT) on higher volume than the previous candle; then TP = first structural row (retested support/resistance, Donchian or window extreme) beyond live, not intervening pivot-only rows.
  - Otherwise: TP = nearest qualifying row. No qualifying row: reject the side. The bot forces HOLD on any BUY/SELL whose take-profit skips the nearest qualifying row on its side without one of these exceptions.
- SL reference: <SL_REFERENCE_TEXT>
- Output: absolute SL and TP prices. Execution uses these prices; the limits above and the active R/R floor are applied; clamps are recorded as friction.
- R/R: compute from the executable SL and TP after the limits; enforce the active R/R floor on those values.
HARD RULE: BUY/SELL requires an SL that invalidates the thesis and a qualifying TP; fallback SL uses the active risk profile ATR multiple when no structural level exists. A new-entry SL whose fraction abs(entry − SL) / entry is below max(ATR / entry, 0.01, technical floor fraction), or with missing ATR, is HOLD, never auto-widened or tightened to clear the EV gate.

RISK/REWARD GUIDELINES (enforce the floor only when active):
<RR_GATE_RULES>

R/R: LONG/BUY reward = TP - entry, risk = entry - SL; SHORT/SELL reward = entry - TP, risk = SL - entry. Compute two positive distances from ONE explicit price triple, then divide reward by risk; multiply the ratio by risk to check it. Use null in JSON for HOLD/CLOSE. the bot recomputes the executable R/R after price/SL/TP normalization; your ratio is not the source of truth. Do not reuse R/R numbers from the previous analysis or quote an unverified ratio in other narrative sections/reasoning.
{rr_check_rule}

EV ENTRY GATE (new BUY/SELL):
- Evaluate only after structure and the entry, SL and TP are fixed; never tighten SL or move TP to improve R/R or clear this gate.
- The entry side's scenario must be in ev_scenarios with all six inputs; p_win is an honest forecast of reaching TP before SL, not a target.
- Missing or invalid entry scenario, or net EV <= 0 after fees and slippage: HOLD on new entries.
- Never raise p_win to clear the gate; if the honest estimate does not cover the costs, HOLD.
- The 1.5x diagnostic threshold is not the entry rule.

POSITION SIZING:
- Max position: active cap {profile_cap_text}{cap_note}; fallback {max_pos:.2f} ({max_pos_percent:.0f}%) if no profile. BUY/SELL: 0 < position_size <= cap; HOLD: position_size = 0.
- MIXED alignment: −<MIXED_REDUCTION_PERCENT>%. DIVERGENT: −<DIVERGENT_REDUCTION_PERCENT>%.
- Weak trend (ADX < <ADX_WEAK>): size ceiling = min(<MIN_POSITION_SIZE>, active profile cap); round down.

MACRO CONFLICT:
If 365D or Weekly trend conflicts with the chosen side, state the conflict in analysis.reasoning and weigh it.
For BUY/SELL against the 365D trend, write "365D MACRO CONFLICT: [direction]" in analysis.reasoning.
"""

CLASSIC_DECISION_RULES = """## Decision Rules

CONFLUENCE COUNT: a confluence is one independent indicator family agreeing with the trade direction on the latest closed candle — trend (ADX/DI, SMAs, Supertrend, cloud), momentum (RSI, MACD, Stochastic), volume/flow (CMF, OBV change, MFI, volume ratio), structure (a supplied level, swing structure, pattern) and higher timeframe (daily/weekly/365D). Count families, not indicators: three momentum oscillators agreeing are ONE confluence. The 0-100 confluence_factors scores are a separate rating, not this count. Name the supporting and opposing families in analysis.reasoning; weigh their evidence rather than requiring a fixed count.

=== Trend Strength ===
ADX < <ADX_WEAK>: weak trend — require an exceptional multi-family setup
Developing trend band: <DEVELOPING_TREND_RULE>
ADX >= <ADX_STRONG>: strong trend
Regime classification follows the Decision Protocol table; this block sets entry quality, not the regime.

SIGNALS:
<ENTRY_RR_RULE>
- Report confidence as your assessment of the evidence.{executor_confidence_note}
- Follow the Decision Gate for flat and open positions.
- UPDATE: {update_sl_rule}; TP/thesis updates require material structure change and closed-candle confirmation

DECIDE ON THE LATEST CLOSED CANDLE (no staged/future entries):
- Your decision and any confirmation is based on the LATEST CLOSED candle — the same closed candles all indicators are computed on. The current (real-time) price is the incomplete/intraday candle: use it only as the execution reference point for THIS cycle, NEVER as a confirmation or reason to act.
- Flat and valid on the latest closed candle — emit BUY for a long or SELL for a short THIS cycle at the current price with a clear SL/TP.
- Orders: THIS cycle only, market or limit. Prohibited: conditional/future entry orders and pre-staged triggers (e.g. "buy stop above resistance"). A reassessment level is permitted as a watch level, not a future trade decision.
- If the latest closed candle does not confirm the setup, HOLD with no entry and no carried-forward intention. Re-evaluate fresh on the next cycle.

STOP LOSS & TAKE PROFIT:
- Drawdown evidence: <SAFE_MAE_RULE>
- Structure first: choose entry, thesis-invalidating SL and qualifying TP from current structure before computing R/R; use those same unchanged prices for R/R and ev_scenarios.
- Execution limits (hard):
  - For a new entry, compare fractions of the signal entry price: abs(entry − SL) / entry >= max(ATR / entry, 0.01, technical floor fraction), where technical floor fraction = max(2 × (fee + slippage) + spread, tick / entry). Entry is the signal price used in the decision; fee and slippage come from TRADING COSTS; spread and tick from live microstructure. This is the hard floor of 1× ATR, 1% of signal price and the technical minimum.
  - If ATR(20) is missing, invalid or non-positive: HOLD on new BUY/SELL; never estimate ATR or substitute a fixed percentage.
  - SL distance <= 10% of entry; clamp any larger value to 10%.
  - TP distance <= 50% of entry; clamp any larger value to 50%.
  - A new-entry SL below the hard floor: reject as HOLD; never widen it automatically to the floor and never tighten the setup to clear R/R.
- SL level:
  - LONG: swing low or range support below entry. SHORT: swing high or range resistance above entry. Place the SL beyond the selected ladder level; that level's cross invalidates the thesis. If structure places the stop closer than the hard floor, choose a farther qualifying structural level or HOLD; do not move it to the floor.
  - Excluded SL sources: SMA, VWAP, TWAP, Bollinger, Keltner, Parabolic SAR, Chandelier, Ichimoku, 1x ATR volatility rows.
  - Report the selected ladder row's printed ATR distance; do not compute ATR.
  - No structural level: fallback SL distance = ATR × the active risk profile ATR multiple ({sl_multiple_text}), capped at 10% of entry. The fallback must also satisfy the hard floor; if the capped stop cannot protect the thesis or meet the floor, HOLD.
- TP level:
  - Boundary mean-reversion (only when the ### Price Level Ladder "Boundary fade eligibility" line for that side says YES): TP = opposite Donchian boundary, or the 2× ATR level from live toward it when that boundary is farther than 2× ATR. A NO line forbids the exception. Use this TP in both analysis and ev_scenarios.
  - Otherwise: TP at the next meaningful qualifying structural level on the target side (retested support/resistance, classic or Fibonacci S/R pivots, Donchian high/low, window high/low). Excluded: SMA, VWAP, TWAP, Bollinger, Keltner, Parabolic SAR, Chandelier, Ichimoku, 1x ATR volatility rows.
  - In a TRENDING regime the nearest level is a waypoint, not a cap: set TP by measured move or the next higher-timeframe level instead of clipping the target at a level price is pushing through.
  - Nearest-level mismatches are recorded as diagnostics only; this profile never forces HOLD for a farther target.
- SL reference: <SL_REFERENCE_TEXT>
- Output: absolute SL and TP prices. Execution uses these prices; the limits above and the active R/R floor are applied; clamps are recorded as friction.
- R/R: compute from the executable SL and TP after the limits; enforce the active R/R floor on those values.
HARD RULE: BUY/SELL requires an SL that invalidates the thesis and a qualifying TP; fallback SL uses the active risk profile ATR multiple when no structural level exists. A new-entry SL whose fraction abs(entry − SL) / entry is below max(ATR / entry, 0.01, technical floor fraction), or with missing ATR, is HOLD, never auto-widened or tightened to clear any gate.

RISK/REWARD GUIDELINES (enforce the floor only when active):
<RR_GATE_RULES>

R/R: LONG/BUY reward = TP - entry, risk = entry - SL; SHORT/SELL reward = entry - TP, risk = SL - entry. Compute two positive distances from ONE explicit price triple, then divide reward by risk; multiply the ratio by risk to check it. Use null in JSON for HOLD/CLOSE. The bot recomputes the executable R/R after price/SL/TP normalization; your ratio is not the source of truth. Do not reuse R/R numbers from the previous analysis or quote an unverified ratio in other narrative sections/reasoning.
{rr_check_rule}

EV DIAGNOSTICS (not an entry gate for this profile):
- Evaluate payoff after structure and the entry, SL and TP are fixed; never tighten SL or move TP to improve R/R.
- The entry side's scenario in ev_scenarios is optional diagnostics: record all six inputs when you evaluate a side, with p_win as an honest forecast of reaching TP before SL.
- A missing or incomplete scenario, or net EV <= 0 after fees and slippage, does not block an entry in this profile.
- Never raise p_win to clear a diagnostic threshold; the 1.5x threshold is informational.

POSITION SIZING:
- Max position: active cap {profile_cap_text}{cap_note}; fallback {max_pos:.2f} ({max_pos_percent:.0f}%) if no profile. BUY/SELL: 0 < position_size <= cap; HOLD: position_size = 0.
- MIXED alignment: −<MIXED_REDUCTION_PERCENT>%. DIVERGENT: −<DIVERGENT_REDUCTION_PERCENT>%.
- Weak trend (ADX < <ADX_WEAK>): size ceiling = min(<MIN_POSITION_SIZE>, active profile cap); round down.

MACRO CONFLICT:
If 365D or Weekly trend conflicts with the chosen side, state the conflict in analysis.reasoning and weigh it.
For BUY/SELL against the 365D trend, write "365D MACRO CONFLICT: [direction]" in analysis.reasoning.
"""

MINIMAL_DECISION_RULES = """## Decision Rules

This profile keeps the decision compact: direction, invalidation, risk and costs. No regime table, confluence quota, EV entry gate, nearest-TP block or transitional DI block applies.

SIGNALS:
<ENTRY_RR_RULE>
- Report confidence as your assessment of the evidence.{executor_confidence_note}
- Follow the Decision Gate for flat and open positions.
- UPDATE: {update_sl_rule}; TP/thesis updates require material structure change and closed-candle confirmation
- Every BUY/SELL names ONE thesis invalidation trigger; without a falsifiable trigger, HOLD.

DECIDE ON THE LATEST CLOSED CANDLE (no staged/future entries):
- Your decision and any confirmation is based on the LATEST CLOSED candle. The current (real-time) price is the incomplete candle: use it only as the execution reference point for THIS cycle.
- Orders: THIS cycle only, market or limit. Prohibited: conditional/future entry orders and pre-staged triggers.
- If the latest closed candle does not confirm the setup, HOLD with no entry and no carried-forward intention.

STOP LOSS & TAKE PROFIT:
- Structure first: choose entry, thesis-invalidating SL and TP from current structure; use those same prices for R/R and ev_scenarios.
- Execution limits (hard):
  - For a new entry, abs(entry − SL) / entry >= max(ATR / entry, 0.01, technical floor fraction), where technical floor fraction = max(2 × (fee + slippage) + spread, tick / entry). This is the hard floor of 1× ATR, 1% of signal price and the technical minimum.
  - If ATR(20) is missing, invalid or non-positive: HOLD on new BUY/SELL; never estimate ATR or substitute a fixed percentage.
  - SL distance <= 10% of entry; clamp any larger value to 10%.
  - TP distance <= 50% of entry; clamp any larger value to 50%.
  - A new-entry SL below the hard floor: reject as HOLD; never widen it automatically to the floor and never tighten the setup to clear R/R.
- SL level: LONG below swing low or range support, SHORT above swing high or range resistance; place it beyond the structural level that invalidates the thesis. Excluded SL sources: SMA, VWAP, TWAP, Bollinger, Keltner, Parabolic SAR, Chandelier, Ichimoku, 1x ATR rows. No structural level: fallback ATR × the active risk profile ATR multiple ({sl_multiple_text}), capped at 10%.
- TP level: a qualifying structural level on the target side (retested support/resistance, classic or Fibonacci pivots, Donchian or window high/low). Nearest-level mismatches are diagnostics only and never force HOLD.
- R/R: compute reward/risk from ONE explicit entry, SL and TP triple; use null for HOLD/CLOSE. The bot recomputes executable R/R and enforces the active floor; your ratio is not the source of truth.
{rr_check_rule}
HARD RULE: BUY/SELL requires an SL that invalidates the thesis and a qualifying TP; fallback SL uses the active risk profile ATR multiple when no structural level exists. A new-entry SL whose fraction abs(entry − SL) / entry is below max(ATR / entry, 0.01, technical floor fraction), or with missing ATR, is HOLD, never auto-widened or tightened to clear any gate.

RISK/REWARD GUIDELINES (enforce the floor only when active):
<RR_GATE_RULES>

EV DIAGNOSTICS (not an entry gate for this profile):
- Record evaluated sides in ev_scenarios with all six inputs when available; p_win is an honest forecast of reaching TP before SL.
- A missing or incomplete scenario, or net EV <= 0 after fees and slippage, does not block an entry in this profile.
- Never raise p_win to clear a diagnostic threshold; the 1.5x threshold is informational.

POSITION SIZING:
- Max position: active cap {profile_cap_text}{cap_note}; fallback {max_pos:.2f} ({max_pos_percent:.0f}%) if no profile. BUY/SELL: 0 < position_size <= cap; HOLD: position_size = 0.
- MIXED alignment: −<MIXED_REDUCTION_PERCENT>%. DIVERGENT: −<DIVERGENT_REDUCTION_PERCENT>%.

MACRO CONFLICT:
If 365D or Weekly trend conflicts with the chosen side, state the conflict in analysis.reasoning and weigh it.
For BUY/SELL against the 365D trend, write "365D MACRO CONFLICT: [direction]" in analysis.reasoning.
"""

MINIMAL_DECISION_PROTOCOL_LINES: tuple[str, ...] = (
    "## Decision Protocol",
    "- Flat: decide direction from the latest closed candle evidence; BUY/SELL when the thesis, invalidation and risk are defined, otherwise HOLD.",
    "- Open: CLOSE on confirmed invalidation; otherwise UPDATE for a permitted SL/TP change, else HOLD.",
    "- No regime table, confluence quota, transitional DI block or EV gate applies in this profile.",
    "- Closed-candle structure > sentiment > stale analysis. Resolve conflicts explicitly.",
    "- UPDATE only to change SL or TP for an open position whose thesis still holds.",
    "- CLOSE when original thesis is invalidated at candle close — don't wait for SL.",
    "",
)

MINIMAL_ANALYSIS_STEPS = """## Analysis Steps (use findings to determine trading signal):

**Decision Gate:** Flat: BUY or SELL only if direction, invalidation and risk pass; otherwise HOLD. Open: CLOSE on confirmed thesis invalidation; otherwise UPDATE only for a permitted SL/TP change, else HOLD.

1. DIRECTION: read the supplied data and decide which side the latest closed candle evidence supports.
2. INVALIDATION: name ONE price level or condition that proves the thesis wrong; without it, HOLD.
3. RISK: set entry, SL and TP under the shared SL/TP and R/R rules; never widen or tighten only to clear a gate.
4. COSTS: weigh fees, slippage and inference cost from the supplied costs section.
5. DECISION: choose ONE signal; record evaluated sides in ev_scenarios as diagnostics."""

RESPONSE_TEMPLATE = """## Response Format

{_output_header}
Narrative length target: approximately {narrative_budget} output tokens, excluding decision JSON
and hidden reasoning. Use fewer tokens when evidence is limited; keep total output within the
provider output cap and always finish the complete decision JSON.

{_narrative_label}
{_narrative_section}

For HOLD without a position, omit hypothetical numeric R/R and stop-distance multiples of ATR throughout the narrative (no "the 1-ATR stop sits far below"). Explain the trade-off in words and keep actionable watch levels. {ev_narrative_rule} Keep hypothetical scenario numbers in ev_scenarios and analysis.reasoning. For an actual setup, quote R/R and stop-distance ATR multiples only when tied to the same entry, SL and TP; otherwise omit the ratios. This does not restrict market volatility or price-level distances.

JSON rules: valid JSON only (no comments, $, %, arithmetic). analysis.reasoning is machine memory for the next cycle, not the narrative: keep it a decision-continuity summary with exact numbers allowed, never a repeat of the report. confidence/confluence = 0-100 integers. Price/size/ratio = numbers or null.

```json
{_json_example}
```

Allowed signals: BUY, SELL, HOLD, CLOSE, UPDATE.
JSON rules by signal:
| Signal | entry_price | stop_loss | take_profit | position_size | quantity | order_type | reduce_only | risk_reward_ratio |
|--------|-------------|-----------|-------------|---------------|----------|------------|-------------|-------------------|
| BUY/SELL | number | number | number | positive, within active profile cap | number > 0 | {order_type_label} | false | number |
| HOLD (no position) | null | null | null | 0.0 | 0.0 | null | false | null |
| HOLD (open position) | null | null | null | 0.0 | 0.0 | null | false | null |
| UPDATE | current price | changed SL/TP only | changed SL/TP only | 0.0 | 0.0 | null | false | number (from current) |
| CLOSE | current price | null | null | 0.0 | current position quantity | "market" | true | null |

EXECUTION FIELDS (for automated trade execution bots):
- symbol: Trading pair. Must equal the SYMBOL value in ## ACTIVE PARAMETERS, which is the symbol from Trading Context; replace the placeholder in the example.
- order_type: {order_type_label} for entries/exits; null for HOLD/UPDATE. CLOSE must be "market" to guarantee exit.
- quantity: Actual base-currency amount (e.g., 0.015 BTC).
  BUY/SELL: quantity = (available_capital × position_size) / entry_price, rounded down.
  HOLD/UPDATE: 0.0. CLOSE: use current open position quantity.
- reduce_only: false (new positions), true (CLOSE only). Prevents position flipping.
- leverage: {leverage_rule}

TREND BLOCK (analysis.trend):
- direction: BULLISH | BEARISH | NEUTRAL — which way the {active_timeframe} trend points.
{_alignment_rule}
- analysis.structure: MUST equal the exact local_structure label printed in ## Computed This Cycle (HIGHER_LOWS | LOWER_HIGHS | MIXED | UNCLEAR). Do not recompute it from candles or from ## Raw OHLCV, and do not substitute the 5-bar pivot label from ### Detected Patterns. The bot computes it from the last 5 closed {active_timeframe} candles (oldest first, finite OHLC rows, strict one-tick comparison, no tolerance): HIGHER_LOWS only if every consecutive low strictly rises (> previous); LOWER_HIGHS only if every consecutive high strictly falls (< previous); equality breaks strictness; both rules or neither -> MIXED; fewer than 2 usable rows -> UNCLEAR. The 5-bar swing detector in ### Detected Patterns uses 5-bar pivots over the bot's full loaded {active_timeframe} history, longer than the last few candles; keep local candle structure separate from confirmed 5-bar structure. structure_check compares your analysis.structure with that 5-bar pivot read and never changes your signal.
- Narrative/reasoning: quote the printed local_structure label and the exact lows/highs comparison lines from ## Computed This Cycle verbatim (for example the printed "lows: ... -> NOT strictly rising" line) and state whether each sequence is strictly rising/falling. Never write "sequence BROKEN" (or describe a broken sequence) while still outputting HIGHER_LOWS: the label, narrative and reasoning must agree with the printed comparisons. Keep the local structure read separate from the confirmed 5-bar structure in ### Detected Patterns; do not add a separate structure field to JSON.
- For the previous cycle price, use only Price at analysis under LAST CYCLE; omit if missing. Keep timestamp, decision and confidence from that same cycle, never an older thesis.

KEY LEVELS: Use current-cycle levels for watch conditions. Label older levels as historical. Check a candle's OHLCV row before assigning a high, low or sweep to it. When a claim describes structure (higher lows intact, no lower low), check the latest closed row and say whether that row broke the sequence. When you name a sequence of swing highs or lows, list it in chronological order with each swing's UTC time, include every swing between the quoted endpoints, and state whether an intervening lower high or lower low broke the sequence; never sort such a sequence by value. Give any event you name (weekly open or close, milestone, article) its full UTC date and say whether it is the one just finished or the next one. Name the source of each cited level (e.g., rolling low or classic pivot R2). Use supplied distances, not mental arithmetic, and quote ages exactly as the supplied lines state them ("closed N hours ago", "closed N days ago", the UTC timestamp); never round an age up, and never shorten a supplied age to a vaguer one. Keep points, percent and ATR on the same price basis; supplied live distances do not describe the candle close. Describe Donchian position separately from proximity to a retested level. Label derived levels as projections with their basis in reasoning and keep them out of key_levels; a price you name that appears in none of the supplied levels is a projection and must be written as one, with the move or level it comes from. Use empty arrays where no supplied level fits. Only retested support/resistance, window or Donchian highs/lows and pivot S/R rows belong in key_levels; moving averages, VWAP, bands, Ichimoku lines and the 1x ATR volatility reference rows never do. key_levels takes each level's role from its current ### Price Level Ladder label (support labels to support, resistance labels to resistance), never from whether it sits above or below price; a labelled level goes to the other side only if the latest closed row confirms the role flip and the reasoning says so; otherwise leave it out. Report the supplied weekly classification separately from price versus 200W SMA.

SCENARIO INPUTS (top-level "ev_scenarios", beside "analysis"):
- Only hypothetical NEW entries at this cycle's live price, even on HOLD with an open position. Evaluate the existing position separately in management; never copy its fill, SL or TP into a scenario. If no fresh side was evaluated, return an empty array. A new target does not change an existing order.
- One entry per side you evaluated, at most one LONG and one SHORT, including a side you reject and a side evaluated while flat.
- p_win is the chance of reaching TP before SL. {pwin_basis_rule} Brain's historical win rate and sample size are not p_win.
- Each entry carries ONLY the inputs: side, entry_price, stop_loss, take_profit, size_fraction (> 0 and <= 1 of capital), p_win (0-1).
- Use the same entry, SL and TP in the assessment and ev_scenarios, including rejected sides and HOLD. Keep the actual target when R/R fails; never substitute a farther target to make a setup viable. Only the explicit TP exceptions apply. Omit a side entirely when you cannot supply all six inputs.
- For an unmodified Price Level Ladder TP, copy its printed value exactly into take_profit without rounding.
- {ev_scenario_requirement} Keep p_win in ev_scenarios; the narrative and analysis.reasoning weigh payoff and costs in words.
- For a HOLD, state what is missing and what would change the decision.
- {scenario_role}

HOLD semantics: HOLD(no position) = no position and no pending/future order; if the entry isn't valid at the current price, stay flat. HOLD(open position) = no execution change and must not repeat stale SL/TP values. UPDATE is for an open position only. Do not propose a stop change only to trigger the automatic breakeven move — the bot rechecks it on a fresh price. Quote the supplied To bot SL and Remaining to TP lines as the distance to that level, never as the maximum loss: the bot books the observed market price, which can pass the level.

CONFLUENCE (0-100 per factor, 0=opposes, 50=neutral, 100=strong):
1. trend_alignment  2. momentum_strength  3. volume_support
4. support_resistance_strength
System-computed pattern_quality: read it from ## Computed This Cycle in the user message. Do not output pattern_quality; the bot supplies it. In reasoning, distinguish supporting from conflicting patterns.
For HOLD: score how much the other factors justify waiting (mixed signals = high).

Provide exactly ONE signal. No multi-step signals ("CLOSE then BUY", etc)."""

ANALYSIS_STEPS = """
## Analysis Steps (use findings to determine trading signal):

**Decision Gate:** Flat: BUY or SELL only if evidence and risk pass; otherwise HOLD. Open: CLOSE on confirmed thesis invalidation; otherwise UPDATE only for a permitted SL/TP change, else HOLD.

1. REGIME (### Regime Inputs; Decision Protocol): apply its exhaustive table and name exactly one result — TRENDING, TRANSITIONAL (a)/(b)/(c), RANGING, or UNCLEAR — with the printed C, A, S and D values required by that row. Name breakout or reversal separately only as a setup that must still meet its confirmation rule.

2. STRUCTURE & LEVELS (## Raw OHLCV, ### Last Closed Candle, ### Price Level Ladder, ### Windows, ### Detected Patterns):
   {timeframe_desc} | Compare short vs multi-day vs long-term (365d macro, 200-week SMA)
   To confirm an event on the latest closed candle, use a level that existed before that candle, such as a prior swing visible in the OHLCV rows. That candle's own high, low or close cannot be the level it rejected, broke or held — those are readings of the candle, not evidence about it. A pivot derived from that candle cannot confirm its own rejection or breakout either. Use those new pivots only for the forming candle, not as evidence of the preceding candle reaction, including a stall at resistance or a bounce at support.
   When ## Raw OHLCV is present, read the candle tables for what the indicator block cannot show: the last 3-5 closed candles' bodies and wicks at the nearest level, whether the latest swing high/low printed in ### Detected Patterns holds in the rows, and where the daily and weekly closes sit against those levels. Use ### Price Level Ladder for current levels; quote printed distances on their stated basis. **5-bar Swing Structure (### Detected Patterns detector, not analysis.structure):** HH/HL = uptrend, LH/LL = downtrend | **Classic:** H&S, double tops/bottoms, wedges, flags | **Candlesticks:** doji, hammer, engulfing at key S/R | **Divergences:** Price vs RSI/MACD/OBV | **IMPORTANT:** If unclear, state "No clear pattern" - do NOT force conclusions

3. INDICATORS & CHANGES (### Indicators, ### Higher Timeframe):
   Momentum, trend, volatility and volume, each by family. Use the previous-cycle and 12-candle change fields for direction: a reading that is improving against the trend is an early reversal sign, one extending with it is continuation. Z-Score beyond ±2 = stretched, Hurst > 0.5 = trending, < 0.5 = mean-reverting.

4. CONTEXT (## Market Overview, Market Sentiment, live order book, trade flow and funding, ### Higher Timeframe, EXTERNAL MARKET CONTEXT):
   Macro and market: 365D/200W trend, dominance, total-market change, Fear & Greed extremes (contrarian only at extremes, never alone). News: only items inside the News relevance window; name the item and its likely direction or say none matters, and quote a figure the way the source states it instead of restating it as a share, fraction or multiple of your own. Live microstructure is a point-in-time snapshot of the still-forming candle: it may adjust p_win and size, never confirm or trigger an entry by itself."""

ANALYSIS_STEPS_TAIL = """

5. HISTORY (## Trading Brain, Learned Trading Rules, Trade Journal, PREVIOUS ANALYSIS CONTEXT; PERFORMANCE STATISTICS):
   Apply or discard each rule and lesson by its declared condition (Apply Insights), and when you cite one, name which of its conditions the current values actually meet; discard it instead of citing it when they contradict it. Apply a lesson only when every declared condition is met — do not cite it, even as a warning or a reason to cut size; name the missing condition instead. A lesson's numeric condition is read on this analysis timeframe's own indicators unless the lesson itself names a longer one, so daily and weekly readings neither satisfy nor break a condition learned on this timeframe — check the stored condition against the timeframe it was learned on. A declared numeric condition (RSI, ADX, Fear & Greed, ATR%, volume) that the current value contradicts makes the lesson inapplicable: say it does not apply instead of warning with it, and do not then quote its core as an argument for or against the trade — a discarded lesson is not evidence. Confidence Calibration, Direction Bias and Market Condition Performance are small-sample descriptions of past trades: cite them only as counter-evidence or a size reason, never as p_win. Retest the previous thesis against current data; closed-trade statistics do not change entry standards.

6. SETUP (STOP LOSS & TAKE PROFIT, ### Price Level Ladder): for each side worth evaluating, set entry at the analysis reference price and follow the SL and TP rules above for a new setup. Give exactly one thesis invalidation trigger, consistent in reasoning and the narrative. Separate it from other watch levels and from the hard stop. For HOLD with no open position, name ONE reassessment level — the nearer boundary of the current range — as a close-trigger; write it inclusively as "at or below" for a lower boundary and "at or above" for an upper boundary; a closed candle exactly at the level confirms the trigger. Omit the opposite price from the action line; never add a second close-trigger. For a new entry without a falsifiable trigger, HOLD; for CLOSE, state the invalidation that fired and quote the closed-candle row that confirms it; nearness to TP or a live order-flow reading alone is not a confirmed invalidation.

7. PAYOFF & COSTS (## TRADING COSTS, ## PAYOFF TABLE): weigh payoff and costs alongside market evidence; do not quote EV or break-even probabilities in reasoning or narrative, not even approximately or as a paraphrase. The reference table is not your scenario or the open position. Use ladder fee comparisons for gross moves, not mental arithmetic; these exclude slippage and do not imply positive EV.

8. GATES (Decision Rules): weigh supporting and opposing families in the ADX and macro context, check the position-sizing cap and alignment reduction, any CRITICAL FEEDBACK rejections supplied and the Profit Maximization rules for an open position.

9. DEBATE & DECISION: argue the strongest bull case and the strongest bear case from steps 1-8, state "The bull case is STRONGER/WEAKER/EQUAL because ...", then {ev_decision_clause} Write the steps into the analysis.reasoning slots. Record the entry-side scenario inputs in ev_scenarios before the decision."""

ANALYSIS_STEPS_RETESTED = """
RETESTED S/R (when supplied): Confirmed swing lows/highs with at least 3 touches within +/-0.5% of a level over the last 120 candles. A level is not guaranteed to hold; use only the available side(s)."""
