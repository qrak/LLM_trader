

import asyncio
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import aiohttp
import chromadb
from aiohttp_client_cache import SQLiteBackend

from src.analyzer import (
    AnalysisResultProcessor,
    MarketDataCollector,
    MarketMetricsCalculator,
    PatternAnalyzer,
    TechnicalCalculator,
    TechnicalFormatter,
)
from src.analyzer.analysis_engine import AnalysisEngine
from src.analyzer.formatters import (
    EVFrameworkFormatter,
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
)
from src.analyzer.nearest_level_validator import NearestLevelValidator
from src.analyzer.pattern_engine import ChartGenerator
from src.analyzer.pattern_engine.indicator_patterns import IndicatorPatternEngine
from src.analyzer.pattern_quality_scorer import PatternQualityScorer
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.risk_reward_validator import RiskRewardValidator
from src.analyzer.trend_validator import TrendValidator
from src.app import POSITION_UPDATE_INTERVAL
from src.composition.startup_support import (
    print_summary_table,
)
from src.config.markets import DEFAULT_STRATEGY_PROFILE
from src.dashboard.dashboard_state import DashboardState
from src.dashboard.market_panel import MarketPanel
from src.dashboard.server import DashboardServer
from src.logger.logger import Logger
from src.logger.market_log_context import MarketLogContext
from src.managers.model_manager import (
    ModelManager,
    ProviderClients,
    ProviderOrchestrator,
)
from src.managers.persistence_manager import PersistenceManager
from src.managers.post_mortem_repository import PostMortemRepository
from src.managers.risk_manager import RiskManager
from src.notifiers import ConsoleNotifier, DiscordNotifier
from src.parsing.unified_parser import UnifiedParser
from src.platforms.ai_providers import (
    AnthropicCompatibleClient,
    CommandCodeRequestPacer,
    DeepSeekClient,
    GoogleAIClient,
    OpenAICompatibleClient,
    OpenRouterClient,
)
from src.platforms.alternative_me import AlternativeMeAPI
from src.platforms.ccxt_market_api import CCXTMarketAPI
from src.platforms.coingecko import CoinGeckoAPI
from src.platforms.defillama import DefiLlamaClient
from src.platforms.exchange_manager import ExchangeManager
from src.platforms.provider_session_store import ProviderSessionStore
from src.rag import (
    CategoryProcessor,
    ContextBuilder,
    IndexManager,
    MarketDataManager,
    NewsManager,
    RagEngine,
    RagFileHandler,
    TickerManager,
)
from src.rag.article_processor import ArticleProcessor
from src.rag.collision_resolver import CategoryCollisionResolver
from src.rag.jev_news_classifier import JevNewsClassifier
from src.rag.local_taxonomy import LocalTaxonomyProvider
from src.rag.market_components import (
    MarketDataCache,
    MarketDataFetcher,
    MarketDataProcessor,
    MarketOverviewBuilder,
)
from src.rag.news_archive import NewsArchive
from src.rag.news_ingestion import ArticleBodyEnricher, RSSNewsProvider
from src.rag.scoring_policy import ArticleScoringPolicy
from src.trading import (
    ExitMonitor,
    MarketConditionsExtractor,
    PositionExtractor,
    TradingAccountService,
    TradingBrainService,
    TradingMemoryService,
    TradingStatisticsService,
    TradingStrategy,
)
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.max_position_size import MaxPositionSizeGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.guards.transitional_di import TransitionalDiGuard
from src.trading.jev_lesson_classifier import JevLessonClassifier
from src.trading.learned_rules import LearnedRuleFilter
from src.trading.portfolio_risk import PortfolioRiskPolicy
from src.trading.position_status_monitor import VERIFICATION_FRESHNESS_FACTOR
from src.trading.post_mortem import PostMortemService
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.strategy_profile import StrategyProfilePolicy, strategy_profile_policy
from src.trading.vector_memory import VectorMemoryService, brain_store_path
from src.utils.format_utils import FormatUtils
from src.utils.indicator_classifier import build_exit_execution_context_from_config
from src.utils.jev_client import JevClient

# pylint: disable=wrong-import-position
from src.utils.keyboard_handler import KeyboardHandler
from src.utils.market_registry import MarketRegistry
from src.utils.microstructure_snapshot_store import MicrostructureSnapshotStore
from src.utils.peak_rates import PeakRates
from src.utils.prompt_budget import PromptBudgetPolicy
from src.utils.timeframe_validator import TimeframeValidator
from src.utils.token_counter import CostStorage, ModelPricing, TokenCounter

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.config.markets import MarketSpec


class ProvisioningMixin:
    config: Any
    console: Any
    logger: Logger
    commandcode_pacer: CommandCodeRequestPacer
    provider_sessions: dict[tuple[str, str, str], str]
    provider_session_store: ProviderSessionStore | None

    _DISCORD_READY_TIMEOUT: ClassVar[float] = 30.0

    def _init_directories(self):

        data_dir = self.config.ROOT_DATA_DIR
        for sub in ("news_cache", "trading", "charts", "markets"):
            os.makedirs(os.path.join(data_dir, sub), exist_ok=True)

    async def _resolve_markets(
        self, exchange_manager: ExchangeManager
    ) -> tuple[MarketRegistry, list[tuple["MarketSpec", str]]]:

        registry = MarketRegistry(
            self.config.ROOT_DATA_DIR, self.config.MARKET_TYPE, self.config.EXCHANGE_SANDBOX,
            self.config.SUPPORTED_EXCHANGES,
        )
        resolved: list[tuple[MarketSpec, str]] = []
        owners: dict[str, int] = {}
        for index, spec in enumerate(self.config.MARKETS, start=1):
            exchange_id = registry.pinned_exchange(spec)
            if exchange_id is None:
                _, exchange_id = await exchange_manager.find_symbol_exchange(spec.pair)
                if exchange_id is None:
                    self.logger.error(
                        "Market row %d (%s %s, exchange auto): no supported exchange lists it now; "
                        "the row is skipped until an exchange is pinned",
                        index, spec.pair, spec.timeframe,
                    )
                    continue
                registry.pin_auto(spec, exchange_id)
                self.logger.info("Market row %d: auto exchange pinned to %s", index, exchange_id)
            bound = spec.with_exchange(exchange_id)
            market_id = registry.market_id(bound)
            if market_id in owners:
                raise RuntimeError(
                    f"Market rows {owners[market_id]} and {index} resolve to the same market {bound.label()}; "
                    "set pair_exchanges explicitly so each exchange, pair and timeframe runs once"
                )
            owners[market_id] = index
            resolved.append((bound, market_id))
        if not resolved:
            raise RuntimeError("No configured market could be resolved to an exchange")
        blockers = registry.removal_blockers([spec for spec, _ in resolved])
        if blockers:
            raise RuntimeError(
                "Refusing to start: these previously active markets still hold an open position and are "
                f"missing from the configuration: {'; '.join(blockers)}. Restore their rows or close the position."
            )
        registry.record_active([spec for spec, _ in resolved])
        return registry, resolved

    @staticmethod
    def _strategy_profile_policy(config: "Config") -> StrategyProfilePolicy:
        policy = strategy_profile_policy(config.STRATEGY_PROFILE)
        if policy.paper_only and config.EXECUTOR_API_ENABLED:
            raise RuntimeError(
                f"{config.MARKET.label()}: strategy profile {policy.name} is paper mode only; "
                "set [executor_api] enabled = false or use strategy_profile = default"
            )
        return policy

    @staticmethod
    def _shared_market_data_keys(resolved: list[tuple["MarketSpec", str]]) -> set[tuple[str, str, str]]:
        keys = [(spec.exchange, spec.pair, spec.timeframe) for spec, _ in resolved]
        return {key for key in keys if keys.count(key) > 1}

    def _capital_account_for(self, config: "Config", shared: dict) -> TradingAccountService:

        accounts = shared.setdefault("capital_accounts", {})
        profile = config.STRATEGY_PROFILE
        key = (profile, config.MARKET.exchange, config.MARKET_TYPE, bool(config.EXCHANGE_SANDBOX))
        account = accounts.get(key)
        if account is not None:
            return account
        account = TradingAccountService(
            self.logger,
            exchange=key[1],
            market_type=key[2],
            sandbox=key[3],
            initial_capital=float(config.DEMO_QUOTE_CAPITAL),
            profile=profile,
        )
        registry = MarketRegistry(
            self.config.ROOT_DATA_DIR,
            self.config.MARKET_TYPE,
            self.config.EXCHANGE_SANDBOX,
            self.config.SUPPORTED_EXCHANGES,
        )
        for market_id, info in registry.known_markets().items():
            if not isinstance(info, dict):
                continue
            if (
                str(info.get("strategy_profile") or DEFAULT_STRATEGY_PROFILE) != profile
                or str(info.get("exchange", "")).lower() != key[1]
                or str(info.get("market_type", "")).lower() != key[2]
                or bool(info.get("sandbox")) != key[3]
            ):
                continue
            try:
                trading_dir = registry.market_dir(market_id) / "trading"
            except ValueError:
                continue
            if not (trading_dir / "trade_history.db").exists():
                continue
            persistence = PersistenceManager(self.logger, data_dir=str(trading_dir))
            account.register(
                market_id=market_id,
                pair=str(info.get("pair", "?")),
                timeframe=str(info.get("timeframe", "?")),
                persistence=persistence,
                active=False,
                recalculate=False,
                profile=profile,
            )
        account.recalculate()
        accounts[key] = account
        self.logger.info(
            "Capital account %s %s (sandbox=%s, profile=%s): initial capital $%s",
            key[1], key[2], key[3], profile, f"{account.initial_capital:,.2f}",
        )
        return account

    async def _provision_market(
        self,
        spec: "MarketSpec",
        market_dir: Path,
        infra: dict,
        apis: dict,
        rag: RagEngine,
        shared: dict,
    ) -> dict:

        config = self.config.for_market(spec, data_dir=str(market_dir))
        self._strategy_profile_policy(config)
        snapshot_key = (spec.exchange, spec.pair, spec.timeframe)
        market_data_cache = (
            shared.get("market_data_cache")
            if snapshot_key in shared.get("shared_market_data_keys", ())
            else None
        )
        for sub in ("trading", "charts"):
            os.makedirs(market_dir / sub, exist_ok=True)
        os.makedirs(brain_store_path(config.DATA_DIR, spec.pair, spec.timeframe), exist_ok=True)
        utils = self._provision_utilities()
        models = self._provision_model_layer(config, utils, shared["cost_storage"])
        analyzer = await self._provision_analyzer_layer(config, infra, apis, utils, rag, models)
        account = self._capital_account_for(config, shared)
        trading = self._provision_trading_layer(
            config, utils, models, account=account, market_id=market_dir.name
        )
        return {
            "config": config,
            "utils": utils,
            "models": models,
            "analyzer": analyzer,
            "trading": trading,
            "market_data_cache": market_data_cache,
        }

    async def _provision_infrastructure(self) -> dict:

        exchange_manager = ExchangeManager(logger=self.logger, config=self.config)
        await exchange_manager.initialize()

        session = aiohttp.ClientSession()
        keyboard_handler = KeyboardHandler(logger=self.logger)

        return {
            "exchange_manager": exchange_manager,
            "session": session,
            "keyboard_handler": keyboard_handler,
        }

    def _provision_utilities(self) -> dict:

        format_utils = FormatUtils()
        parser = UnifiedParser(self.logger, format_utils=format_utils)
        token_counter = TokenCounter()
        prompt_budget = PromptBudgetPolicy(
            token_counter, self.logger,
            brain_max_tokens=self.config.BRAIN_MAX_TOKENS,
            request_max_tokens=self.config.PROMPT_MAX_TOKENS,
            context_windows=self.config.MODEL_CONTEXT_WINDOWS,
            safety_margin_percent=self.config.PROMPT_SAFETY_MARGIN_PERCENT,
        )
        timeframe_validator = TimeframeValidator()
        collision_resolver = CategoryCollisionResolver()

        return {
            "format_utils": format_utils,
            "parser": parser,
            "token_counter": token_counter,
            "prompt_budget": prompt_budget,
            "timeframe_validator": timeframe_validator,
            "collision_resolver": collision_resolver,
        }

    async def _provision_platforms(self, infra: dict) -> dict:

        self.logger.info(
            "  -> Fetching CoinGecko coin catalog & initializing market APIs..."
        )
        coingecko_cache_ttl_seconds = int(
            self.config.RAG_COINGECKO_UPDATE_INTERVAL_HOURS * 3600
        )
        coingecko_backend = SQLiteBackend(
            cache_name=os.path.join(self.config.ROOT_DATA_DIR, "cache", "coingecko_cache.db"),
            expire_after=coingecko_cache_ttl_seconds,
        )

        coingecko = CoinGeckoAPI(
            logger=self.logger,
            cache_backend=coingecko_backend,
            cache_dir=os.path.join(self.config.DATA_DIR, "market_data"),
            api_key=self.config.COINGECKO_API_KEY,
            update_interval_hours=self.config.RAG_COINGECKO_UPDATE_INTERVAL_HOURS,
            global_api_url=self.config.RAG_COINGECKO_GLOBAL_API_URL,
            api_base_url=self.config.RAG_COINGECKO_API_BASE_URL,
        )
        await coingecko.initialize()
        self.logger.info(
            "  -> CoinGecko API ready (%d unique symbols mapped)",
            len(coingecko.symbol_to_id_map),
        )

        news_client = RSSNewsProvider(
            self.logger,
            self.config,
            enricher=ArticleBodyEnricher(
                logger=self.logger,
                config=self.config,
            ),
        )

        defillama = DefiLlamaClient(
            logger=self.logger,
            session=infra["session"],
            cache_dir=os.path.join(self.config.ROOT_DATA_DIR, "cache"),
            update_interval_hours=self.config.RAG_DEFILLAMA_UPDATE_INTERVAL_HOURS,
            fetch_timeout_seconds=self.config.RAG_DEFILLAMA_FETCH_TIMEOUT_SECONDS,
            max_stale_hours=self.config.RAG_DEFILLAMA_MAX_STALE_HOURS,
            base_url=self.config.RAG_DEFILLAMA_BASE_URL,
            stablecoins_url=self.config.RAG_DEFILLAMA_STABLECOINS_URL,
        )

        alternative_me = AlternativeMeAPI(
            logger=self.logger,
            data_dir=os.path.join(self.config.DATA_DIR, "market_data"),
            cache_update_hours=self.config.RAG_ALTERNATIVE_ME_UPDATE_INTERVAL_HOURS,
            base_url=self.config.RAG_ALTERNATIVE_ME_BASE_URL,
        )
        await alternative_me.initialize()

        return {
            "coingecko": coingecko,
            "news": news_client,
            "market": CCXTMarketAPI(
                logger=self.logger,
                exchange_manager=infra["exchange_manager"],
            ),
            "defillama": defillama,
            "alternative_me": alternative_me,
        }

    async def _provision_rag_layer(
        self, infra: dict, apis: dict, utils: dict
    ) -> RagEngine:

        self.logger.info(
            "  -> Loading news cache, taxonomy & building RAG search index..."
        )
        file_handler = RagFileHandler(
            logger=self.logger,
            config=self.config,
            unified_parser=utils["parser"],
            coin_names=apis["coingecko"].coin_name,
        )
        symbol_name_map = file_handler.load_symbol_name_map()

        article_processor = ArticleProcessor(
            logger=self.logger,
            unified_parser=utils["parser"],
            format_utils=utils["format_utils"],
            symbol_name_map=symbol_name_map,
        )
        news_manager = NewsManager(
            logger=self.logger,
            file_handler=file_handler,
            news_client=apis["news"],
            session=infra["session"],
            article_processor=article_processor,
            news_archive=NewsArchive(os.path.join(file_handler.data_dir, "news_archive"), self.logger),
            min_body_chars=self.config.RAG_NEWS_ENRICH_MIN_CHARS,
        )

        marker_fetcher = MarketDataFetcher(
            self.logger,
            apis["coingecko"],
            infra["exchange_manager"],
            apis["market"],
            apis["defillama"],
            quote_currency=self.config.RAG_MARKET_OVERVIEW_QUOTE,
        )
        market_processor = MarketDataProcessor(self.logger, utils["parser"])
        data_manager = MarketDataManager(
            self.logger,
            file_handler,
            apis["coingecko"],
            apis["market"],
            infra["exchange_manager"],
            unified_parser=utils["parser"],
            fetcher=marker_fetcher,
            processor=market_processor,
            cache=MarketDataCache(self.logger, file_handler),
            overview_builder=MarketOverviewBuilder(self.logger, market_processor),
        )

        category_processor = CategoryProcessor(
            self.logger, utils["collision_resolver"], utils["parser"], file_handler
        )
        jev_client = self._build_jev_client(self.config)
        jev_news_classifier = (
            JevNewsClassifier(
                logger=self.logger,
                client=jev_client,
                journal_path=Path(self.config.DATA_DIR) / "jev_news.jsonl",
                model=self.config.JEV_MODEL,
            )
            if jev_client is not None
            else None
        )
        engine = RagEngine(
            logger=self.logger,
            config=self.config,
            coingecko_api=apis["coingecko"],
            news_manager=news_manager,
            market_data_manager=data_manager,
            index_manager=IndexManager(self.logger, article_processor),
            category_fetcher=LocalTaxonomyProvider(
                self.logger,
                categories_file=os.path.join(self.config.DATA_DIR, "categories.json"),
            ),
            category_processor=category_processor,
            ticker_manager=TickerManager(
                self.logger, file_handler, infra["exchange_manager"]
            ),
            context_builder=ContextBuilder(
                self.logger,
                utils["token_counter"],
                self.config,
                ArticleScoringPolicy(config=self.config),
                article_processor,
                symbol_name_map=symbol_name_map,
            ),
            jev_news_classifier=jev_news_classifier,
        )
        await engine.initialize()
        db_size = engine.news_manager.get_database_size() if engine.news_manager is not None else 0
        self.logger.info(
            "  -> RAG engine ready (%d news articles indexed)",
            db_size,
        )
        return engine

    def _provision_model_layer(
        self, config: "Config", utils: dict, cost_storage: CostStorage
    ) -> dict:

        provider_clients = self._provider_clients(config)
        orchestrator = ProviderOrchestrator(
            self.logger, config, provider_clients, prompt_budget=utils["prompt_budget"],
        )

        manager = ModelManager(
            logger=self.logger,
            config=config,
            unified_parser=utils["parser"],
            token_counter=utils["token_counter"],
            cost_storage=cost_storage,
            model_pricing=ModelPricing(peak_rates=PeakRates()),
            orchestrator=orchestrator,
            provider_clients=provider_clients,
        )
        self.logger.info("  -> AI provider ready: %s", config.PROVIDER)

        return {"manager": manager}

    def _provider_clients(self, config: "Config") -> ProviderClients:

        provider = config.PROVIDER.lower()
        timeframe = config.TIMEFRAME
        headers = {"User-Agent": OpenAICompatibleClient.USER_AGENT}
        if provider == "googleai" and config.GOOGLE_STUDIO_API_KEY:
            return ProviderClients(google=GoogleAIClient(
                config.GOOGLE_STUDIO_API_KEY, config.GOOGLE_STUDIO_MODEL, self.logger, timeframe,
            ))
        if provider == "openrouter" and config.OPENROUTER_API_KEY:
            return ProviderClients(openrouter=OpenRouterClient(
                config.OPENROUTER_API_KEY, config.OPENROUTER_BASE_URL, self.logger, timeframe,
            ))
        if provider == "deepseek" and config.DEEPSEEK_API_KEY:
            return ProviderClients(deepseek=DeepSeekClient(
                config.DEEPSEEK_API_KEY, config.DEEPSEEK_BASE_URL, self.logger, timeframe,
            ))
        if provider == "opencode" and config.OPENCODE_API_KEY:
            session = self._session_header("x-opencode-session", config.OPENCODE_BASE_URL, config.OPENCODE_MODEL)
            return ProviderClients(opencode=OpenAICompatibleClient(
                config.OPENCODE_API_KEY, config.OPENCODE_BASE_URL, self.logger,
                default_headers=headers | session, retry_timeframe=timeframe, retry_on_empty=True,
            ))
        if provider == "commandcode" and config.COMMANDCODE_API_KEY:
            session = self._session_header(
                "CommandCode-Session-Id", config.COMMANDCODE_BASE_URL, config.COMMANDCODE_MODEL
            )
            return ProviderClients(commandcode=OpenAICompatibleClient(
                config.COMMANDCODE_API_KEY, config.COMMANDCODE_BASE_URL, self.logger,
                default_headers=headers | session, retry_timeframe=timeframe, retry_on_empty=True,
                request_pacer=self.commandcode_pacer,
            ))
        if provider == "meta" and config.META_AI_API_KEY:
            return ProviderClients(meta=OpenAICompatibleClient(
                config.META_AI_API_KEY, config.META_BASE_URL, self.logger,
                default_headers=headers, retry_timeframe=timeframe,
            ))
        if provider == "custom" and config.CUSTOM_BASE_URL:
            custom_headers = config.CUSTOM_HEADERS
            if config.CUSTOM_PROTOCOL == "anthropic":
                return ProviderClients(custom=AnthropicCompatibleClient(
                    config.CUSTOM_API_KEY, config.CUSTOM_BASE_URL, self.logger, timeframe,
                    default_headers=custom_headers,
                ))
            return ProviderClients(custom=OpenAICompatibleClient(
                config.CUSTOM_API_KEY, config.CUSTOM_BASE_URL, self.logger,
                default_headers=headers | custom_headers, retry_timeframe=timeframe,
            ))
        return ProviderClients()

    def _session_header(self, name: str, base_url: str, model: str) -> dict[str, str]:

        key = (name, base_url, model)
        store = getattr(self, "provider_session_store", None)
        if store is not None:
            session_id = store.get_or_create(name, base_url, model)
            self.provider_sessions[key] = session_id
            return {name: session_id}
        session_id = self.provider_sessions.setdefault(
            key, f"llm-trader-{uuid.uuid4().hex[:16]}"
        )
        return {name: session_id}

    async def _provision_analyzer_layer(
        self, config: "Config", infra: dict, apis: dict, utils: dict, rag: RagEngine, models: dict
    ) -> dict:

        overview_fmt = MarketOverviewFormatter(self.logger, utils["format_utils"])
        long_term_fmt = LongTermFormatter(self.logger, utils["format_utils"])

        market_fmt = MarketFormatter(
            self.logger,
            utils["format_utils"],
            config,
            utils["token_counter"],
            overview_fmt,
            long_term_fmt,
        )

        tech_calc = TechnicalCalculator(self.logger, utils["format_utils"])
        pattern_analyzer = PatternAnalyzer(
            indicator_pattern_engine=IndicatorPatternEngine(format_utils=utils["format_utils"]),
            logger=self.logger,
        )
        try:
            self.logger.info(
                "  -> Warming up Numba JIT pattern engine (compiling 50+ indicator kernels)..."
            )
            pattern_analyzer.warmup()
            self.logger.info("  -> Numba JIT pattern engine compiled & warm")
        except Exception as warmup_error:  # noqa: BLE001
            self.logger.warning(
                "Pattern analyzer warm-up could not run: %s", warmup_error
            )

        ev_fmt = EVFrameworkFormatter(config, utils["format_utils"])
        ladder_formatter = PriceLevelLadderFormatter(utils["format_utils"])

        prompt_builder = PromptBuilder(
            config.TIMEFRAME,
            self.logger,
            config,
            utils["format_utils"],
            overview_fmt,
            long_term_fmt,
            TechnicalFormatter(tech_calc, self.logger, utils["format_utils"]),
            market_fmt,
            OhlcvTableFormatter(utils["format_utils"]),
            ev_formatter=ev_fmt,
            level_ladder_formatter=ladder_formatter,
            timeframe_validator=utils["timeframe_validator"],
            template_manager=TemplateManager(
                config, self.logger, utils["timeframe_validator"],
                format_utils=utils["format_utils"],
            ),
        )

        engine = AnalysisEngine(
            self.logger,
            rag,
            models["manager"],
            apis["market"],
            config,
            tech_calc,
            pattern_analyzer,
            prompt_builder,
            MarketDataCollector(
                self.logger, rag, apis["alternative_me"], session=infra["session"]
            ),
            MarketMetricsCalculator(self.logger),
            AnalysisResultProcessor(
                models["manager"],
                self.logger,
                utils["parser"],
                TrendValidator(),
                PatternQualityScorer(),
                RiskRewardValidator(),
                nearest_level_validator=NearestLevelValidator(ladder_formatter),
            ),
            ChartGenerator(
                self.logger,
                config,
                formatter=utils["format_utils"].fmt,
                format_utils=utils["format_utils"],
            ),
            snapshot_store=MicrostructureSnapshotStore(self.logger, config.DATA_DIR),
            exchange_manager=infra.get("exchange_manager"),
        )

        return {"engine": engine, "ev_formatter": ev_fmt}

    def _build_jev_client(self, config: "Config") -> JevClient | None:

        if not config.JEV_ENABLED:
            return None
        provider = config.JEV_PROVIDER
        api_key = config.JEV_API_KEY
        model = config.JEV_MODEL
        if not api_key:
            self.logger.warning(
                "Jev provider %s is enabled but %s is missing; Jev classification is disabled",
                provider,
                config.JEV_API_KEY_ENV,
            )
            return None
        self.logger.info("  -> Jev ready (%s, %s)", provider, model)
        return JevClient(
            url=config.JEV_URL,
            model=model,
            api_key=api_key,
            timeout_seconds=config.JEV_TIMEOUT_SECONDS,
            input_cost_per_million=config.JEV_INPUT_COST_PER_MILLION,
        )

    def _provision_trading_layer(
        self,
        config: "Config",
        utils: dict,
        models: dict,
        account: TradingAccountService | None = None,
        market_id: str | None = None,
    ) -> dict:

        policy = self._strategy_profile_policy(config)
        persistence = PersistenceManager(
            self.logger, data_dir=os.path.join(config.DATA_DIR, "trading")
        )
        if account is not None and market_id is not None:
            account.register(
                market_id=market_id,
                pair=config.CRYPTO_PAIR,
                timeframe=config.TIMEFRAME,
                provider=config.PROVIDER,
                persistence=persistence,
                active=True,
                profile=config.STRATEGY_PROFILE,
            )
            self.logger.info(
                "Market %s %s shares %s %s capital account: current $%s, allocated $%s",
                config.CRYPTO_PAIR,
                config.TIMEFRAME,
                account.exchange,
                account.market_type,
                f"{account.get_current_capital():,.2f}",
                f"{account.get_allocated_capital():,.2f}",
            )

        trade_db_path = os.path.join(
            config.DATA_DIR, "trading", "trade_history.db"
        )
        post_mortem_repo = PostMortemRepository(
            logger=self.logger, db_path=trade_db_path
        )

        risk_manager = RiskManager(self.logger, config)

        brain_path = brain_store_path(
            config.DATA_DIR,
            config.CRYPTO_PAIR,
            config.TIMEFRAME,
        )

        self.logger.info(
            "  -> Connecting to ChromaDB trade memory at %s...", brain_path
        )
        chroma_client = chromadb.PersistentClient(path=brain_path)

        timeframe = config.TIMEFRAME
        timeframe_minutes = config.TIMEFRAME_MINUTES

        vector_memory = VectorMemoryService(
            self.logger,
            chroma_client,
            timeframe_minutes=timeframe_minutes,
        )
        exit_execution_context = build_exit_execution_context_from_config(
            config, timeframe
        )
        tightening_policy = StopLossTighteningPolicy.from_config(config)

        brain_service = TradingBrainService(
            self.logger,
            persistence,
            vector_memory,
            exit_execution_context=exit_execution_context,
            timeframe_minutes=timeframe_minutes,
            tightening_policy=tightening_policy,
            post_mortem_repo=post_mortem_repo,
            prompt_budget=utils["prompt_budget"],
            max_position_size=config.MAX_POSITION_SIZE,
        )

        try:
            prune_results = vector_memory.prune_aged_documents()
            for coll_name, count in prune_results.items():
                if count > 0:
                    self.logger.info(
                        "ChromaDB maintenance: removed %d documents from %s",
                        count,
                        coll_name,
                    )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("ChromaDB startup maintenance failed: %s", e)

        memory_service = TradingMemoryService(
            self.logger,
            persistence,
            max_memory=10,
            vector_memory=vector_memory,
            initial_capital=config.DEMO_QUOTE_CAPITAL,
        )
        statistics_service = TradingStatisticsService(self.logger, persistence, account=account)
        exit_monitor = ExitMonitor(config, timeframe, POSITION_UPDATE_INTERVAL, logger=self.logger)
        exit_monitor.validate()
        guards = [ConfiguredSymbolGuard(), MaxPositionSizeGuard()]
        if policy.transitional_di_enabled:
            guards.append(TransitionalDiGuard(brain_service.get_dynamic_thresholds))
        guard_pipeline = GuardPipeline(guards)
        self.logger.info(
            "Order guard pipeline active: %s", ", ".join(guard_pipeline.guard_names)
        )

        jev_client = self._build_jev_client(config)
        jev_classifier = (
            JevLessonClassifier(
                logger=self.logger,
                client=jev_client,
                journal_path=Path(config.DATA_DIR) / "trading" / "jev_lessons.jsonl",
                model=config.JEV_MODEL,
            )
            if jev_client is not None
            else None
        )
        post_mortem_service = PostMortemService(
            logger=self.logger,
            model_manager=models["manager"],
            unified_parser=utils["parser"],
            repository=post_mortem_repo,
            jev_classifier=jev_classifier,
        )

        strategy = TradingStrategy(
            self.logger,
            persistence,
            brain_service,
            statistics_service,
            memory_service,
            risk_manager,
            config,
            PositionExtractor(),
            conditions_extractor=MarketConditionsExtractor(self.logger),
            tightening_policy=tightening_policy,
            guard_pipeline=guard_pipeline,
            post_mortem_service=post_mortem_service,
            account=account,
            portfolio_risk_policy=PortfolioRiskPolicy(),
            learned_rule_filter=LearnedRuleFilter(),
        )

        return {
            "strategy": strategy,
            "account": account,
            "persistence": persistence,
            "brain_service": brain_service,
            "memory_service": memory_service,
            "statistics_service": statistics_service,
            "exit_monitor": exit_monitor,
            "post_mortem_repo": post_mortem_repo,
        }

    async def _provision_notifiers(self, utils: dict) -> dict:

        notifier = None
        task = None
        bot = None

        if self.config.DISCORD_BOT_ENABLED and self.config.BOT_TOKEN_DISCORD:
            try:
                import discord

                from src.notifiers.filehandler import DiscordFileHandler

                intents = discord.Intents.default()
                intents.message_content = False
                intents.reactions = False
                intents.typing = False
                intents.presences = False

                bot = discord.Client(intents=intents)

                file_handler = DiscordFileHandler(
                    bot=bot,
                    logger=self.logger,
                    config=self.config,
                    tracking_file=os.path.join(self.config.DATA_DIR, "tracked_messages.json"),
                    cleanup_interval=7200,
                )

                notifier = DiscordNotifier(
                    self.logger,
                    self.config,
                    utils["parser"],
                    utils["format_utils"],
                    bot,
                    file_handler,
                )

                task = asyncio.create_task(notifier.start())
                await asyncio.wait_for(
                    notifier.wait_until_ready(), timeout=self._DISCORD_READY_TIMEOUT
                )
            except Exception as e:  # noqa: BLE001
                detail = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                self.logger.warning(
                    "Discord initialization failed: %s. Falling back to console output.",
                    detail,
                )
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    if bot is not None:
                        await bot.close()
                    task = None
                notifier = ConsoleNotifier(
                    self.logger, self.config, utils["parser"], utils["format_utils"]
                )
        else:
            notifier = ConsoleNotifier(
                self.logger, self.config, utils["parser"], utils["format_utils"]
            )

        return {"notifier": notifier, "task": task}

    def _display_startup_summary(
        self, apis: dict, rag: RagEngine, markets: list[dict], init_duration: float
    ) -> None:

        symbols_count = (
            len(apis["coingecko"].symbol_to_id_map)
            if apis.get("coingecko")
            else 0
        )
        news_count = (
            rag.news_manager.get_database_size()  # type: ignore[reportOptionalMemberAccess]
            if rag
            else 0
        )
        guards_count = len(markets[0]["trading"]["strategy"].guard_pipeline.guard_names) if markets else 0

        summary_stats = {
            "Symbols mapped": f"{symbols_count:,}",
            "News articles indexed": f"{news_count:,}",
            "Vector memory active": "ChromaDB (condition-ranked, no embedding model)",
            "Order guard rules": f"{guards_count}",
        }
        for index, market in enumerate(markets, start=1):
            config = market["config"]
            summary_stats[f"Market {index}"] = (
                f"{config.CRYPTO_PAIR} {config.TIMEFRAME} @ {config.MARKET.exchange} · "
                f"{config.PROVIDER} · {config.STRATEGY_PROFILE}"
            )
            with MarketLogContext.bind(MarketLogContext.identity(config)):
                self.logger.info(
                    "Effective configuration: market=%s pair=%s timeframe=%s (%s min/candle) exchange=%s provider=%s "
                    "strategy_profile=%s "
                    "chart_candles=%s candle_limit=%s data_dir=%s",
                    index,
                    config.CRYPTO_PAIR,
                    config.TIMEFRAME,
                    config.TIMEFRAME_MINUTES,
                    config.MARKET.exchange,
                    config.PROVIDER,
                    config.STRATEGY_PROFILE,
                    config.AI_CHART_CANDLE_LIMIT,
                    config.CANDLE_LIMIT,
                    config.DATA_DIR,
                )
        print_summary_table(self.console, init_duration, summary_stats)

        dashboard_url = f"http://localhost:{self.config.DASHBOARD_PORT}"
        self.console.print()
        force_analysis = "[bold]'a'[/] force analysis  " if len(markets) == 1 else ""
        self.console.print(
            f"  [dim]Keyboard commands:[/] {force_analysis}"
            "[bold]'d'[/] toggle dashboard  [bold]'h'[/] help  [bold]'q'[/] quit  "
            "[bold]'Shift+R'[/] reload",
        )
        self.console.print(
            f"  [bold green]Dashboard →[/] [link={dashboard_url}]{dashboard_url}[/]"
        )
        self.console.print()

    def _provision_dashboard_layer(self, infra: dict, markets: list[dict], cost_storage: CostStorage) -> dict:

        panels = []
        for market in markets:
            state = DashboardState()
            strategy: TradingStrategy = market["trading"]["strategy"]
            strategy.set_dashboard_state(state)
            state.venue_stop_provider = lambda view, owner=strategy: owner.dashboard_venue_stop(
                view,
                self.config.RECONCILE_INTERVAL_SECONDS * VERIFICATION_FRESHNESS_FACTOR,
            )
            market["dashboard_state"] = state
            market["force_analysis_event"] = asyncio.Event()
            brain_service = market["trading"]["brain_service"]
            panels.append(MarketPanel(
                market_id=market["market_id"],
                config=market["config"],
                brain_service=brain_service,
                vector_memory=brain_service.vector_memory if brain_service else None,
                analysis_engine=market["analyzer"]["engine"],
                persistence=market["trading"]["persistence"],
                post_mortem_repo=market["trading"]["post_mortem_repo"],
                dashboard_state=state,
                account=market["trading"].get("account"),
            ))

        dashboard_server = DashboardServer(
            markets=panels,
            config=self.config,
            logger=self.logger,
            unified_parser=markets[0]["utils"]["parser"],
            exchange_manager=infra["exchange_manager"],
            host=self.config.DASHBOARD_HOST,
            port=self.config.DASHBOARD_PORT,
            cost_storage=cost_storage,
        )
        return {"dashboard_server": dashboard_server, "panels": panels}
