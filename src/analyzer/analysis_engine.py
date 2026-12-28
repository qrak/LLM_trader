
import asyncio
import copy
import io
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from src.analyzer.data_fetcher import DataFetcher
from src.logger.logger import Logger
from src.managers.market_data_snapshot import (
    MarketDataSlot,
    MarketDataSnapshot,
    MarketDataUnavailable,
)
from src.trading.data_models import MarketSnapshot
from src.trading.strategy_profile import normalize_strategy_profile
from src.trading.threshold_defaults import apply_defaults
from src.utils.indicator_classifier import (
    build_exit_execution_context_from_config,
    classify_bb_position,
    classify_macd_signal,
    classify_market_sentiment,
    classify_order_book_bias,
    classify_rsi_level,
    classify_trend_direction,
    classify_volatility_level,
    classify_volume_state,
    resolve_scalar,
)
from src.utils.pattern_recency import filter_recent_patterns
from src.utils.profiler import profile_performance
from src.utils.timeframe_validator import TimeframeValidator

from .analysis_context import AnalysisContext
from .ev_diagnostics import EVInputs

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.managers.model_manager import ModelManager
    from src.rag import RagEngine


class AnalysisEngine:
    def __init__(
        self,
        logger: Logger,
        rag_engine: "RagEngine",
        model_manager: "ModelManager",
        market_api,
        config: "Config",
        technical_calculator=None,
        pattern_analyzer=None,
        prompt_builder=None,
        data_collector=None,
        metrics_calculator=None,
        result_processor=None,
        chart_generator=None,
        snapshot_store=None,
    ) -> None:

        # pylint: disable=too-many-arguments, too-many-locals
        self.logger = logger

        self.config = config
        self.exchange = None
        self.symbol = None
        self.base_symbol = None
        self.context: AnalysisContext | None = None
        self.article_urls = {}
        self.last_rag_query = ""
        self._snapshot_store = snapshot_store
        self.previous_microstructure_snapshots: dict[str, dict[str, Any]] = (
            snapshot_store.load() if snapshot_store is not None else {}
        )

        try:
            self.timeframe = TimeframeValidator.validate_and_normalize(self.config.TIMEFRAME)
            self.limit = self.config.CANDLE_LIMIT
        except ValueError as e:
            self.logger.error("Invalid configured timeframe: %s", e)
            raise
        except Exception:  # pylint: disable=broad-exception-caught
            self.logger.exception("Error loading configuration values")
            raise
        self.model_manager = model_manager
        self.technical_calculator = technical_calculator
        self.pattern_analyzer = pattern_analyzer
        self.prompt_builder = prompt_builder
        self.data_collector = data_collector
        self.metrics_calculator = metrics_calculator
        self.result_processor = result_processor
        self.chart_generator = chart_generator

        self.rag_engine = rag_engine
        self.market_api = market_api

        self.token_counter = self.model_manager.token_counter

        self.last_generated_prompt: str | None = None
        self.last_generated_system_prompt: str | None = None
        self.last_prompt_timestamp: str | None = None
        self.last_prompt_metadata: dict[str, Any] | None = None
        self.last_prompt_lint: dict[str, Any] | None = None
        self.last_llm_response: str | None = None
        self.last_response_timestamp: str | None = None
        self.last_response_validation: dict[str, Any] | None = None
        self.last_chart_buffer: io.BytesIO | None = None

    def initialize_for_symbol(self, symbol: str, exchange, timeframe=None) -> None:

        self.symbol = symbol
        self.exchange = exchange
        self.base_symbol = symbol.split("/")[0] if "/" in symbol else symbol

        effective_timeframe = TimeframeValidator.validate_and_normalize(timeframe or self.timeframe)
        if effective_timeframe != self.timeframe:
            self.logger.warning(
                "Timeframe override: configured=%s effective=%s",
                self.timeframe,
                effective_timeframe,
            )

        self.context = AnalysisContext(symbol)
        profile_value = getattr(self.config, "STRATEGY_PROFILE", None)
        self.context.strategy_profile = normalize_strategy_profile(
            profile_value if isinstance(profile_value, str) else None
        )
        self.context.exchange = exchange.name if exchange.name else str(exchange)
        self.context.timeframe = effective_timeframe

        data_fetcher = DataFetcher(exchange, self.logger)

        assert self.data_collector is not None
        self.data_collector.initialize(
            data_fetcher=data_fetcher,
            symbol=symbol,
            exchange=exchange,
            timeframe=effective_timeframe,
            limit=self.limit
        )

        assert self.prompt_builder is not None
        self.prompt_builder.timeframe = effective_timeframe

        self.article_urls = {}

        assert self.token_counter is not None
        self.token_counter.reset_session_stats()

    @profile_performance
    async def analyze_market(
        self,
        provider: str | None = None,
        model: str | None = None,
        previous_response: str | None = None,
        previous_indicators: dict[str, Any] | None = None,
        position_context: str | None = None,
        brain_service = None,
        earlier_responses: list[dict[str, Any]] | None = None,
        previous_cycle_facts: dict[str, Any] | None = None,
        last_analysis_time: str | None = None,
        current_ticker: dict[str, Any] | None = None,
        dynamic_thresholds: dict[str, Any] | None = None,
        ev_inputs: EVInputs | None = None,
        market_data_snapshot: MarketDataSnapshot | None = None,
    ) -> dict[str, Any]:

        try:
            if not await self._collect_market_data(market_data_snapshot):
                return {"error": "Failed to collect market data", "details": "Data collection failed"}

            if (
                brain_service is not None
                and self.symbol is not None
                and self.context is not None
                and self.context.ohlcv_candles is not None
            ):
                brain_service.resolve_post_exit_audits(self.symbol, self.context.ohlcv_candles)

            async def run_technical_analysis():
                await self._perform_technical_analysis()

            async def run_rag_analysis():
                if market_data_snapshot is not None:
                    return (
                        market_data_snapshot.rag_context,
                        copy.deepcopy(market_data_snapshot.article_urls),
                        market_data_snapshot.rag_query,
                    )
                return await self._collect_rag_context(current_ticker)

            results = await asyncio.gather(
                self._enrich_market_context(
                    current_ticker=current_ticker,
                    market_data_snapshot=market_data_snapshot,
                ),
                run_technical_analysis(),
                run_rag_analysis(),
                return_exceptions=True,
            )

            if isinstance(results[0], BaseException):
                self.logger.error("Market context enrichment subtask failed: %s", results[0])

            if isinstance(results[1], BaseException):
                self.logger.error("Technical analysis subtask failed: %s", results[1])

            if isinstance(results[2], BaseException):
                self.logger.error("RAG analysis subtask failed: %s", results[2])
                market_context, rag_urls, rag_query = None, {}, None
            else:
                market_context, rag_urls, rag_query = results[2]

            self.article_urls = dict(rag_urls)
            self.last_rag_query = rag_query

            if market_context:
                assert self.prompt_builder is not None
                self.prompt_builder.add_custom_instruction(market_context)
            else:
                self.logger.warning("No market context available for %s", self.symbol)

            brain_context = None
            if brain_service and self.context.technical_data:  # type: ignore[reportOptionalMemberAccess]
                brain_context = await self._generate_brain_context_from_current_indicators(
                    brain_service, self.context.technical_data  # type: ignore[reportOptionalMemberAccess]
                )

            chart_task = asyncio.create_task(self._render_chart_for_humans())
            try:
                analysis_result = await self._generate_ai_analysis(
                    provider, model, previous_response,
                    previous_indicators, position_context,
                    brain_context, last_analysis_time, dynamic_thresholds,
                    ev_inputs=ev_inputs,
                    earlier_responses=earlier_responses,
                    previous_cycle_facts=previous_cycle_facts,
                )
            finally:
                await asyncio.gather(chart_task, return_exceptions=True)

            assert self.prompt_builder is not None

            return analysis_result

        except Exception as e:  # pylint: disable=broad-exception-caught
            self.logger.exception("Analysis failed")
            return {"error": str(e), "recommendation": "HOLD"}
        finally:
            if self.prompt_builder is not None:
                self.prompt_builder.custom_instructions = []

    async def _collect_market_data(self, market_data_snapshot: MarketDataSnapshot | None = None) -> bool:

        if market_data_snapshot is not None:
            self._apply_market_data_snapshot(market_data_snapshot)
            return True
        assert self.data_collector is not None
        data_result = await self.data_collector.collect_data(self.context)
        if not data_result["success"]:
            self.logger.error("Failed to collect market data: %s", data_result["errors"])
            return False

        self.article_urls = dict(self.data_collector.article_urls)

        return True

    def _apply_market_data_snapshot(self, snapshot: MarketDataSnapshot) -> None:

        assert self.context is not None
        self.context.ohlcv_candles = snapshot.ohlcv_candles.copy()
        self.context.current_price = snapshot.current_price
        self.context.timestamps = list(snapshot.timestamps)
        self.context.long_term_data = copy.deepcopy(snapshot.long_term_data)
        self.context.weekly_ohlcv = (
            None if snapshot.weekly_ohlcv is None else snapshot.weekly_ohlcv.copy()
        )
        self.context.sentiment = copy.deepcopy(snapshot.sentiment)
        self.article_urls = copy.deepcopy(snapshot.article_urls)
        self.last_rag_query = snapshot.rag_query

    async def load_market_data_snapshot(
        self,
        slot: MarketDataSlot,
        current_ticker: dict[str, Any] | None = None,
    ) -> MarketDataSnapshot:

        assert self.data_collector is not None
        if self.context is None or self.symbol != slot.pair or self.context.timeframe != slot.timeframe:
            raise MarketDataUnavailable(
                f"Analyzer bound to {self.symbol} {self.context.timeframe if self.context else None} "
                f"cannot load {slot.pair} {slot.timeframe}"
            )
        temp_context = AnalysisContext(slot.pair)
        temp_context.exchange = self.context.exchange
        temp_context.timeframe = slot.timeframe
        data_result = await self.data_collector.collect_data(temp_context)
        if not data_result["success"]:
            raise MarketDataUnavailable("; ".join(data_result.get("errors", [])))
        if temp_context.ohlcv_candles is None or temp_context.current_price is None:
            raise MarketDataUnavailable(f"No OHLCV data for {slot.pair} {slot.timeframe}")
        (market_overview, microstructure, coin_details), (rag_context, article_urls, rag_query) = (
            await asyncio.gather(
                self._fetch_market_enrichment(current_ticker),
                self._snapshot_rag_context(current_ticker),
            )
        )
        return MarketDataSnapshot(
            slot=slot,
            ohlcv_candles=temp_context.ohlcv_candles,
            current_price=temp_context.current_price,
            timestamps=list(temp_context.timestamps or []),
            long_term_data=temp_context.long_term_data,
            weekly_ohlcv=temp_context.weekly_ohlcv,
            sentiment=temp_context.sentiment,
            market_overview=market_overview,
            microstructure=microstructure,
            coin_details=coin_details,
            current_ticker=copy.deepcopy(current_ticker),
            rag_context=rag_context,
            article_urls=dict(article_urls),
            rag_query=rag_query,
        )

    async def _collect_rag_context(
        self,
        current_ticker: dict[str, Any] | None,
    ) -> tuple[str | None, dict[str, Any], str | None]:

        assert self.symbol is not None
        query = self.rag_engine.build_context_query(self.symbol, current_ticker)
        self.logger.debug("RAG context query: %s", query)
        market_context = await self.rag_engine.retrieve_context(
            query,
            self.symbol,
            k=self.rag_engine.config.RAG_NEWS_LIMIT
        )
        rag_urls: dict[str, Any] = {}
        try:
            rag_urls = self.rag_engine.get_latest_article_urls_snapshot()
        except Exception as e:  # pylint: disable=broad-exception-caught  # noqa: BLE001
            self.logger.warning("Could not retrieve article URLs from RAG engine: %s", e)
        return market_context, rag_urls, query

    async def _snapshot_rag_context(
        self,
        current_ticker: dict[str, Any] | None,
    ) -> tuple[str | None, dict[str, Any], str | None]:
        try:
            return await self._collect_rag_context(current_ticker)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Shared RAG context fetch failed: %s", exc)
            return None, {}, None

    async def _enrich_market_context(
        self,
        current_ticker: dict[str, Any] | None = None,
        market_data_snapshot: MarketDataSnapshot | None = None,
    ) -> None:

        assert self.context is not None
        if market_data_snapshot is not None:
            market_overview = copy.deepcopy(market_data_snapshot.market_overview)
            microstructure = self._safe_microstructure_context(market_data_snapshot.microstructure)
            self.context.coin_details = copy.deepcopy(market_data_snapshot.coin_details)
            self.context.market_overview = market_overview
            self.context.market_microstructure = microstructure
            return
        market_overview, microstructure, coin_details = await self._fetch_market_enrichment(
            current_ticker
        )
        microstructure = self._safe_microstructure_context(microstructure)
        self.context.market_overview = market_overview
        self.context.market_microstructure = microstructure
        self.context.coin_details = coin_details

    def _safe_microstructure_context(self, microstructure: dict[str, Any] | None) -> dict[str, Any]:
        if not microstructure:
            return {}
        try:
            return self._apply_microstructure_snapshot_context(copy.deepcopy(microstructure))
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Invalid market microstructure snapshot: %s", exc)
            return {}

    async def _fetch_market_enrichment(
        self,
        current_ticker: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:

        async def _fetch_overview() -> dict[str, Any]:
            try:
                overview = await self.rag_engine.get_market_overview()
                return overview if isinstance(overview, dict) else {}
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to fetch market overview: %s", e)
                return {}

        async def _fetch_microstructure() -> dict[str, Any]:
            try:
                assert self.data_collector is not None
                ms = await self.data_collector.data_fetcher.fetch_market_microstructure(
                    self.symbol,
                    cached_ticker=current_ticker
                )
                return ms if isinstance(ms, dict) else {}
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to fetch market microstructure: %s", e)
                return {}

        async def _fetch_coin_details() -> dict[str, Any]:
            if not self.market_api:
                return {}
            try:
                details = await self.market_api.get_coin_details(self.base_symbol)
                if not details:
                    self.logger.warning("No coin details found for %s", self.base_symbol)
                return details if isinstance(details, dict) else {}
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to fetch coin details for %s: %s", self.base_symbol, e)
                return {}

        market_overview, microstructure, coin_details = await asyncio.gather(
            _fetch_overview(),
            _fetch_microstructure(),
            _fetch_coin_details(),
            return_exceptions=False
        )
        return market_overview, microstructure, coin_details

    def _copy_comparison_bucket(self, bucket: dict[str, Any]) -> dict[str, float]:

        return {
            "bid_depth": float(bucket.get("bid_depth", 0.0)),
            "ask_depth": float(bucket.get("ask_depth", 0.0)),
            "imbalance": float(bucket.get("imbalance", 0.0))
        }

    def _build_order_book_comparison_state(self, order_book: dict[str, Any]) -> dict[str, Any]:

        return {
            "timestamp": order_book.get("timestamp"),
            "spread": float(order_book.get("spread", 0.0)),
            "spread_percent": float(order_book.get("spread_percent", 0.0)),
            "bid_depth": float(order_book.get("bid_depth", 0.0)),
            "ask_depth": float(order_book.get("ask_depth", 0.0)),
            "imbalance": float(order_book.get("imbalance", 0.0)),
            "best_bid_size": float(order_book.get("best_bid_size", 0.0)),
            "best_ask_size": float(order_book.get("best_ask_size", 0.0)),
            "depth_by_level": {
                key: self._copy_comparison_bucket(bucket)
                for key, bucket in order_book.get("depth_by_level", {}).items()
            },
            "liquidity_near_mid": {
                key: self._copy_comparison_bucket(bucket)
                for key, bucket in order_book.get("liquidity_near_mid", {}).items()
            }
        }

    def _build_order_book_deltas(
        self,
        current_order_book: dict[str, Any],
        previous_order_book: dict[str, Any] | None
    ) -> dict[str, Any]:

        if not previous_order_book:
            return {}

        current_timestamp = current_order_book.get("timestamp")
        previous_timestamp = previous_order_book.get("timestamp")
        snapshot_interval_seconds = None
        if current_timestamp and previous_timestamp:
            snapshot_interval_seconds = max(0.0, (current_timestamp - previous_timestamp) / 1000)

        top_10_current = current_order_book.get("depth_by_level", {}).get("10", {})
        top_10_previous = previous_order_book.get("depth_by_level", {}).get("10", {})
        near_mid_current = current_order_book.get("liquidity_near_mid", {}).get("10bps", {})
        near_mid_previous = previous_order_book.get("liquidity_near_mid", {}).get("10bps", {})

        return {
            "snapshot_interval_seconds": snapshot_interval_seconds,
            "spread": float(current_order_book.get("spread", 0.0)) - float(previous_order_book.get("spread", 0.0)),
            "spread_percent": float(current_order_book.get("spread_percent", 0.0)) - float(previous_order_book.get("spread_percent", 0.0)),
            "bid_depth": float(current_order_book.get("bid_depth", 0.0)) - float(previous_order_book.get("bid_depth", 0.0)),
            "ask_depth": float(current_order_book.get("ask_depth", 0.0)) - float(previous_order_book.get("ask_depth", 0.0)),
            "imbalance": float(current_order_book.get("imbalance", 0.0)) - float(previous_order_book.get("imbalance", 0.0)),
            "best_bid_size": float(current_order_book.get("best_bid_size", 0.0)) - float(previous_order_book.get("best_bid_size", 0.0)),
            "best_ask_size": float(current_order_book.get("best_ask_size", 0.0)) - float(previous_order_book.get("best_ask_size", 0.0)),
            "top_10": {
                "bid_depth": float(top_10_current.get("bid_depth", 0.0)) - float(top_10_previous.get("bid_depth", 0.0)),
                "ask_depth": float(top_10_current.get("ask_depth", 0.0)) - float(top_10_previous.get("ask_depth", 0.0)),
                "imbalance": float(top_10_current.get("imbalance", 0.0)) - float(top_10_previous.get("imbalance", 0.0)),
            },
            "near_mid_10bps": {
                "bid_depth": float(near_mid_current.get("bid_depth", 0.0)) - float(near_mid_previous.get("bid_depth", 0.0)),
                "ask_depth": float(near_mid_current.get("ask_depth", 0.0)) - float(near_mid_previous.get("ask_depth", 0.0)),
                "imbalance": float(near_mid_current.get("imbalance", 0.0)) - float(near_mid_previous.get("imbalance", 0.0)),
            }
        }

    def _apply_microstructure_snapshot_context(self, microstructure: dict[str, Any]) -> dict[str, Any]:

        snapshot_context = {
            "is_live_snapshot": True,
            "configured_timeframe": self.context.timeframe if self.context else self.timeframe,
            "comparison_basis": "previous_analysis_cycle_snapshot",
            "comparison_available": False
        }

        order_book = microstructure.get("order_book")
        if not order_book:
            microstructure["snapshot_context"] = snapshot_context
            return microstructure

        assert self.symbol is not None
        previous_snapshot = self.previous_microstructure_snapshots.get(self.symbol, {})
        previous_order_book = previous_snapshot.get("order_book")
        order_book_delta = self._build_order_book_deltas(order_book, previous_order_book)
        if order_book_delta:
            order_book["delta_from_previous_snapshot"] = order_book_delta
            snapshot_context["comparison_available"] = True

        microstructure["order_book"] = order_book
        microstructure["snapshot_context"] = snapshot_context
        assert self.symbol is not None
        self.previous_microstructure_snapshots[self.symbol] = {
            "timestamp": microstructure.get("timestamp"),
            "order_book": self._build_order_book_comparison_state(order_book)
        }
        if self._snapshot_store is not None:
            self._snapshot_store.save(self.previous_microstructure_snapshots)
        return microstructure

    async def _perform_technical_analysis(self) -> None:

        await self._calculate_technical_indicators()

        await self._process_long_term_data()

        assert self.metrics_calculator is not None
        assert self.pattern_analyzer is not None
        assert self.context is not None
        await asyncio.to_thread(self.metrics_calculator.update_period_metrics, self.context)

        technical_patterns = await asyncio.to_thread(
            self.pattern_analyzer.detect_patterns,
            self.context.ohlcv_candles,
            self.context.technical_history,
            self.context.long_term_data,
            self.context.timestamps
        )

        total_candles = len(self.context.ohlcv_candles) if self.context.ohlcv_candles is not None else None
        technical_patterns = filter_recent_patterns(
            technical_patterns, total_candles, self.context.timeframe
        )

        if any(technical_patterns.values()):
            self.context.technical_patterns = technical_patterns

    async def _generate_ai_analysis(
        self,
        provider: str | None,
        model: str | None,
        previous_response: str | None = None,
        previous_indicators: dict[str, Any] | None = None,
        position_context: str | None = None,
        brain_context: str | None = None,
        last_analysis_time: str | None = None,
        dynamic_thresholds: dict[str, Any] | None = None,
        ev_inputs: EVInputs | None = None,
        earlier_responses: list[dict[str, Any]] | None = None,
        previous_cycle_facts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        assert self.prompt_builder is not None
        assert self.result_processor is not None
        assert self.context is not None
        pattern_quality = self.result_processor.compute_pattern_quality(self.context)
        timeframe_alignment = self.result_processor.compute_timeframe_alignment(self.context)
        adx_strong_threshold = apply_defaults(dynamic_thresholds)["adx_strong_threshold"]
        system_prompt = self.prompt_builder.build_system_prompt(
            self.context,
            dynamic_thresholds,
        )
        history = self.prompt_builder.template_manager.build_history_section(
            self.prompt_builder.timeframe,
            previous_response,
            brain_context,
            last_analysis_time,
            earlier_responses,
            previous_cycle_facts=previous_cycle_facts,
        )
        prompt = self.prompt_builder.build_prompt(
            context=self.context,
            previous_indicators=previous_indicators,
            position_context=position_context,
            ev_inputs=ev_inputs,
            history=history,
            pattern_quality=pattern_quality,
            timeframe_alignment=timeframe_alignment,
            adx_strong_threshold=adx_strong_threshold,
        )
        assert self.prompt_builder is not None
        prompt_metadata = self.prompt_builder.get_prompt_metadata()
        assert self.prompt_builder is not None
        assert self.token_counter is not None
        prompt_lint = self.prompt_builder.validate_and_warn(system_prompt, prompt, self.token_counter)
        self.last_prompt_metadata = prompt_metadata
        self.last_prompt_lint = prompt_lint
        if prompt_lint["warnings"]:
            self.logger.warning("Prompt preflight warnings: %s", prompt_lint["warnings"])
        model_call_started = time.perf_counter()
        analysis_result = await self._execute_ai_request(
            system_prompt, prompt, provider, model,
            adx_strong_threshold=adx_strong_threshold,
        )
        self.logger.info(
            "Model call completed in %.1fs", time.perf_counter() - model_call_started
        )

        analysis_result["article_urls"] = self.article_urls
        analysis_result["rag_query"] = self.last_rag_query
        assert self.context is not None
        analysis_result["timeframe"] = self.context.timeframe
        actual_provider, actual_model = self.model_manager.describe_provider_and_model(
            provider, model
        )
        analysis_result["provider"] = actual_provider
        analysis_result["model"] = actual_model
        analysis_result["prompt_metadata"] = prompt_metadata
        analysis_result["prompt_lint"] = prompt_lint

        assert self.context is not None
        if self.context.technical_data:
            analysis_result["technical_data"] = self.context.technical_data

        if self.context.sentiment:
            analysis_result["sentiment"] = self.context.sentiment

        if self.context.market_microstructure:
            analysis_result["market_microstructure"] = self.context.market_microstructure

        if self.last_generated_prompt:
            analysis_result["generated_prompt"] = self.last_generated_prompt

        if self.last_generated_system_prompt:
            analysis_result["generated_system_prompt"] = self.last_generated_system_prompt

        return analysis_result

    async def _execute_ai_request(
        self,
        system_prompt: str,
        prompt: str,
        provider: str | None,
        model: str | None,
        adx_strong_threshold: float | None = None,
    ) -> dict[str, Any]:

        if provider and model:
            self.logger.info("Using admin-specified provider: %s, model: %s", provider, model)

        assert self.result_processor is not None
        self.result_processor.context = self.context

        self.last_generated_prompt = prompt
        self.last_generated_system_prompt = system_prompt
        self.last_prompt_timestamp = datetime.now(UTC).isoformat()

        assert self.result_processor is not None
        result = await self.result_processor.process_analysis(
            system_prompt, prompt, provider=provider, model=model,
            adx_strong_threshold=adx_strong_threshold,
        )
        self.last_llm_response = result.get("raw_response")
        self.last_response_timestamp = datetime.now(UTC).isoformat()
        self.last_response_validation = result.get("response_validation")
        return result

    async def _render_chart_for_humans(self) -> None:

        chart_image = await self._generate_chart_image()
        if chart_image is None:
            self.logger.warning("Chart render failed; the dashboard keeps the previous image")
            return
        self.last_chart_buffer = io.BytesIO(chart_image.getvalue())

    async def _generate_chart_image(self) -> io.BytesIO | None:

        try:
            assert self.context is not None
            if self.context.ohlcv_candles is None or len(self.context.ohlcv_candles) == 0:
                self.logger.warning("No OHLCV data available for chart generation")
                return None

            timestamps = self.context.timestamps

            technical_history = self.context.technical_history

            assert self.chart_generator is not None
            assert self.symbol is not None
            chart_image = await self.chart_generator.create_chart_image(
                ohlcv=self.context.ohlcv_candles,
                technical_history=technical_history,
                pair_symbol=self.symbol,
                timeframe=self.context.timeframe,
                save_to_disk=self.config.DEBUG_SAVE_CHARTS,
                timestamps=timestamps
            )

            if isinstance(chart_image, str):
                with open(chart_image, "rb") as f:  # noqa: ASYNC230
                    img_buffer = io.BytesIO(f.read())
                    img_buffer.seek(0)
                    return img_buffer
            else:
                return chart_image

        except Exception as e:  # pylint: disable=broad-exception-caught  # noqa: BLE001
            self.logger.error("Failed to generate chart image: %s", e)
            return None

    async def _calculate_technical_indicators(self) -> None:

        assert self.technical_calculator is not None
        assert self.context is not None
        indicators = await asyncio.to_thread(
            self.technical_calculator.get_indicators,
            self.context.ohlcv_candles
        )

        self.context.technical_history = indicators

        technical_data = {}
        for key, values in indicators.items():
            try:
                if values is None or np.isnan(values).all():
                    continue

                if isinstance(values, np.ndarray) and values.ndim == 1:
                    technical_data[key] = float(values[-1])

                elif isinstance(values, np.ndarray) and values.ndim > 1:
                    technical_data[key] = [float(values[i, -1]) for i in range(values.shape[0])]

                elif isinstance(values, tuple) and all(isinstance(item, np.ndarray) for item in values):
                    technical_data[key] = [float(array[-1]) for array in values]

                elif isinstance(values, list):
                    if all(isinstance(item, np.ndarray) for item in values):
                        technical_data[key] = [float(array[-1]) for array in values]
                    else:
                        technical_data[key] = values

                else:
                    technical_data[key] = float(values)  # type: ignore

            except (IndexError, TypeError, ValueError) as e:
                self.logger.warning("Could not process indicator '%s': %s", key, e)
                continue

        self.context.technical_data = technical_data

    async def _process_long_term_data(self) -> None:

        if self.context.long_term_data is None:  # type: ignore[reportOptionalMemberAccess]
            self.logger.debug("No long-term data available to process")
            return

        if "data" not in self.context.long_term_data or self.context.long_term_data["data"] is None:  # type: ignore[reportOptionalMemberAccess]
            self.logger.debug("Long-term data contains no OHLCV data")
            return

        try:
            assert self.technical_calculator is not None
            long_term_indicators = await asyncio.to_thread(
                self.technical_calculator.get_long_term_indicators,
                self.context.long_term_data["data"]  # type: ignore[reportOptionalMemberAccess]
            )

            self.context.long_term_data.update(long_term_indicators)  # type: ignore[reportOptionalMemberAccess]

        except Exception as e:  # pylint: disable=broad-exception-caught  # noqa: BLE001
            self.logger.error("Error processing long-term data: %s", str(e))

        if self.context.weekly_ohlcv is not None:  # type: ignore[reportOptionalMemberAccess]
            try:
                assert self.technical_calculator is not None
                weekly_macro = await asyncio.to_thread(
                    self.technical_calculator.get_weekly_macro_indicators,
                    self.context.weekly_ohlcv  # type: ignore[reportOptionalMemberAccess]
                )
                self.context.weekly_macro_indicators = weekly_macro  # type: ignore[reportOptionalMemberAccess]

                if "weekly_macro_trend" in weekly_macro:
                    trend = weekly_macro["weekly_macro_trend"]
                    self.logger.info("Weekly Macro: %s (%s%%)", trend.get("trend_direction"), trend.get("confidence_score"))
                    if trend.get("cycle_phase"):
                        self.logger.info("Cycle Phase: %s", trend["cycle_phase"])
            except Exception as e:  # pylint: disable=broad-exception-caught  # noqa: BLE001
                self.logger.error("Error calculating weekly macro indicators: %s", str(e))
                self.context.weekly_macro_indicators = None  # type: ignore[reportOptionalMemberAccess]
        else:
            self.context.weekly_macro_indicators = None  # type: ignore[reportOptionalMemberAccess]

    @profile_performance
    async def _generate_brain_context_from_current_indicators(
        self, brain_service, technical_data: dict[str, Any],
    ) -> str:

        # pylint: disable=too-many-branches, too-many-statements, too-many-locals
        trend_direction = classify_trend_direction(technical_data)

        adx_value = technical_data.get("adx", 0.0)

        volatility_level = classify_volatility_level(technical_data)

        rsi_level = classify_rsi_level(technical_data)

        macd_signal = classify_macd_signal(technical_data)

        volume_state = classify_volume_state(technical_data)

        assert self.context is not None
        bb_position = classify_bb_position(technical_data, self.context.current_price)

        is_weekend = datetime.now(UTC).weekday() >= 5

        market_sentiment = classify_market_sentiment(self.context.sentiment)

        order_book_bias = classify_order_book_bias(self.context.market_microstructure)

        rsi_value = technical_data.get("rsi", 50.0)
        exit_execution_context = build_exit_execution_context_from_config(
            self.config,
            self.timeframe,
        )

        choppiness = resolve_scalar(technical_data.get("choppiness"))
        atr_percentage = resolve_scalar(technical_data.get("atr_percent"))
        mfi = resolve_scalar(technical_data.get("mfi"))
        cmf = resolve_scalar(technical_data.get("cmf"))
        vwap = resolve_scalar(technical_data.get("vwap"))
        _st_dir = resolve_scalar(technical_data.get("supertrend_direction"))
        supertrend_direction = (
            "Bullish" if _st_dir > 0 else "Bearish" if _st_dir < 0 else "NEUTRAL"
        )

        snapshot = MarketSnapshot(
            trend_direction=trend_direction,
            adx=adx_value,
            rsi=rsi_value,
            volatility_level=volatility_level,
            rsi_level=rsi_level,
            macd_signal=macd_signal,
            volume_state=volume_state,
            bb_position=bb_position,
            is_weekend=is_weekend,
            market_sentiment=market_sentiment,
            order_book_bias=order_book_bias,
            exit_execution_context=exit_execution_context,
            choppiness=choppiness,
            atr_percentage=atr_percentage,
            mfi=mfi,
            cmf=cmf,
            vwap=vwap,
            supertrend_direction=supertrend_direction,
        )

        return await asyncio.to_thread(brain_service.get_context, snapshot)
