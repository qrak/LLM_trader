

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any, ClassVar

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
from src.analyzer.decision_gate import DecisionGate, DecisionsClient
from src.analyzer.formatters import (
    EVFrameworkFormatter,
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
)
from src.analyzer.pattern_engine import ChartGenerator
from src.analyzer.pattern_engine.indicator_patterns import IndicatorPatternEngine
from src.analyzer.pattern_quality_scorer import PatternQualityScorer
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.risk_reward_validator import RiskRewardValidator
from src.analyzer.trend_validator import TrendValidator
from src.app import POSITION_UPDATE_INTERVAL
from src.composition.startup_support import (
    EMBEDDING_MODEL,
    configure_hf_hub_auth,
    get_best_device,
    print_summary_table,
)
from src.dashboard.routers.ws_router import ConnectionManager
from src.dashboard.server import DashboardServer
from src.logger.logger import Logger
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
    TradingBrainService,
    TradingMemoryService,
    TradingStatisticsService,
    TradingStrategy,
)
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.max_position_size import MaxPositionSizeGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.position_status_monitor import (
    DEFAULT_RECONCILE_INTERVAL_SECONDS,
    VERIFICATION_FRESHNESS_FACTOR,
)
from src.trading.post_mortem import PostMortemService
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.vector_memory import VectorMemoryService, brain_store_path
from src.utils.format_utils import FormatUtils
from src.utils.indicator_classifier import build_exit_execution_context_from_config

# pylint: disable=wrong-import-position
from src.utils.keyboard_handler import KeyboardHandler
from src.utils.microstructure_snapshot_store import MicrostructureSnapshotStore
from src.utils.peak_rates import PeakRates
from src.utils.prompt_budget import PromptBudgetPolicy
from src.utils.timeframe_validator import TimeframeValidator
from src.utils.token_counter import CostStorage, ModelPricing, TokenCounter


class ProvisioningMixin:
    config: Any
    console: Any
    logger: Logger

    _DISCORD_READY_TIMEOUT: ClassVar[float] = 30.0

    def _init_directories(self):

        data_dir = self.config.DATA_DIR
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "news_cache"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "trading"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "charts"), exist_ok=True)

        brain_dir = brain_store_path(
            data_dir, self.config.CRYPTO_PAIR, self.config.TIMEFRAME
        )
        os.makedirs(brain_dir, exist_ok=True)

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
            cache_name="cache/coingecko_cache.db",
            expire_after=coingecko_cache_ttl_seconds,
        )

        coingecko = CoinGeckoAPI(
            logger=self.logger,
            cache_backend=coingecko_backend,
            cache_dir=os.path.join(self.config.DATA_DIR, "market_data"),
            api_key=self.config.COINGECKO_API_KEY,
            update_interval_hours=self.config.RAG_COINGECKO_UPDATE_INTERVAL_HOURS,
            global_api_url=self.config.RAG_COINGECKO_GLOBAL_API_URL,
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
            cache_dir="cache",
            update_interval_hours=self.config.RAG_DEFILLAMA_UPDATE_INTERVAL_HOURS,
        )

        alternative_me = AlternativeMeAPI(
            logger=self.logger,
            data_dir=os.path.join(self.config.DATA_DIR, "market_data"),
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
        )
        await engine.initialize()
        db_size = engine.news_manager.get_database_size() if engine.news_manager is not None else 0
        self.logger.info(
            "  -> RAG engine ready (%d news articles indexed)",
            db_size,
        )
        return engine

    def _provision_model_layer(self, utils: dict) -> dict:

        provider_clients = self._provider_clients()
        orchestrator = ProviderOrchestrator(
            self.logger, self.config, provider_clients, prompt_budget=utils["prompt_budget"],
        )

        manager = ModelManager(
            logger=self.logger,
            config=self.config,
            unified_parser=utils["parser"],
            token_counter=utils["token_counter"],
            cost_storage=CostStorage(
                file_path=os.path.join(self.config.DATA_DIR, "trading", "api_costs.json")
            ),
            model_pricing=ModelPricing(peak_rates=PeakRates()),
            orchestrator=orchestrator,
            provider_clients=provider_clients,
        )
        self.logger.info("  -> AI provider ready: %s", self.config.PROVIDER)

        return {"manager": manager}

    def _provider_clients(self) -> ProviderClients:

        provider = self.config.PROVIDER.lower()
        timeframe = self.config.TIMEFRAME
        headers = {"User-Agent": OpenAICompatibleClient.USER_AGENT}
        if provider == "googleai" and self.config.GOOGLE_STUDIO_API_KEY:
            return ProviderClients(google=GoogleAIClient(
                self.config.GOOGLE_STUDIO_API_KEY, self.config.GOOGLE_STUDIO_MODEL, self.logger, timeframe,
            ))
        if provider == "openrouter" and self.config.OPENROUTER_API_KEY:
            return ProviderClients(openrouter=OpenRouterClient(
                self.config.OPENROUTER_API_KEY, self.config.OPENROUTER_BASE_URL, self.logger, timeframe,
            ))
        if provider == "deepseek" and self.config.DEEPSEEK_API_KEY:
            return ProviderClients(deepseek=DeepSeekClient(
                self.config.DEEPSEEK_API_KEY, self.config.DEEPSEEK_BASE_URL, self.logger, timeframe,
            ))
        if provider == "opencode" and self.config.OPENCODE_API_KEY:
            session = {"x-opencode-session": f"llm-trader-{uuid.uuid4().hex[:16]}"}
            return ProviderClients(opencode=OpenAICompatibleClient(
                self.config.OPENCODE_API_KEY, self.config.OPENCODE_BASE_URL, self.logger,
                default_headers=headers | session, retry_timeframe=timeframe,
            ))
        if provider == "commandcode" and self.config.COMMANDCODE_API_KEY:
            return ProviderClients(commandcode=OpenAICompatibleClient(
                self.config.COMMANDCODE_API_KEY, self.config.COMMANDCODE_BASE_URL, self.logger,
                default_headers=headers, retry_timeframe=timeframe,
            ))
        if provider == "meta" and self.config.META_AI_API_KEY:
            return ProviderClients(meta=OpenAICompatibleClient(
                self.config.META_AI_API_KEY, self.config.META_BASE_URL, self.logger,
                default_headers=headers, retry_timeframe=timeframe,
            ))
        if provider == "custom" and self.config.CUSTOM_BASE_URL:
            if self.config.CUSTOM_PROTOCOL == "anthropic":
                return ProviderClients(custom=AnthropicCompatibleClient(
                    self.config.CUSTOM_API_KEY, self.config.CUSTOM_BASE_URL, self.logger, timeframe,
                ))
            return ProviderClients(custom=OpenAICompatibleClient(
                self.config.CUSTOM_API_KEY, self.config.CUSTOM_BASE_URL, self.logger,
                default_headers=headers, retry_timeframe=timeframe,
            ))
        return ProviderClients()

    async def _provision_analyzer_layer(
        self, infra: dict, apis: dict, utils: dict, rag: RagEngine, models: dict
    ) -> dict:

        overview_fmt = MarketOverviewFormatter(self.logger, utils["format_utils"])
        long_term_fmt = LongTermFormatter(self.logger, utils["format_utils"])

        market_fmt = MarketFormatter(
            self.logger,
            utils["format_utils"],
            self.config,
            utils["token_counter"],
            overview_fmt,
            long_term_fmt,
        )

        tech_calc = TechnicalCalculator(self.logger, utils["format_utils"])
        pattern_analyzer = PatternAnalyzer(
            indicator_pattern_engine=IndicatorPatternEngine(), logger=self.logger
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

        ev_fmt = EVFrameworkFormatter(self.config, utils["format_utils"])

        prompt_builder = PromptBuilder(
            self.config.TIMEFRAME,
            self.logger,
            self.config,
            utils["format_utils"],
            overview_fmt,
            long_term_fmt,
            TechnicalFormatter(tech_calc, self.logger, utils["format_utils"]),
            market_fmt,
            OhlcvTableFormatter(utils["format_utils"]),
            ev_formatter=ev_fmt,
            level_ladder_formatter=PriceLevelLadderFormatter(utils["format_utils"]),
            timeframe_validator=utils["timeframe_validator"],
            template_manager=TemplateManager(
                self.config, self.logger, utils["timeframe_validator"],
            ),
        )

        engine = AnalysisEngine(
            self.logger,
            rag,
            models["manager"],
            apis["market"],
            self.config,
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
                decision_gate=self._build_decision_gate(),
            ),
            ChartGenerator(
                self.logger,
                self.config,
                formatter=utils["format_utils"].fmt,
                format_utils=utils["format_utils"],
            ),
            snapshot_store=MicrostructureSnapshotStore(self.logger, self.config.DATA_DIR),
        )

        return {"engine": engine, "ev_formatter": ev_fmt}

    def _build_decision_gate(self) -> DecisionGate | None:

        mode = self.config.DECISION_GATE_MODE
        if mode == "off":
            return None
        self.logger.info("  -> Decisions gate ready (mode: %s)", mode)
        return DecisionGate(
            logger=self.logger,
            client=DecisionsClient(
                url=self.config.DECISION_GATE_URL,
                model=self.config.DECISION_GATE_MODEL,
                api_key=self.config.OPENROUTER_API_KEY or "",
                timeout_seconds=self.config.DECISION_GATE_TIMEOUT_SECONDS,
            ),
            mode=mode,
            min_confidence_pct=self.config.DECISION_GATE_MIN_CONFIDENCE_PCT,
            journal_path=Path(self.config.DATA_DIR) / "trading" / "decisions_gate.jsonl",
        )

    def _load_embedding_model(self, device: str) -> Any:

        if self.config.EMBEDDING_BACKEND == "onnx":
            from src.trading.onnx_embedder import OnnxEmbedder

            return OnnxEmbedder(
                self.config.EMBEDDING_ONNX_DIR, self.config.EMBEDDING_ONNX_IDLE_RELEASE_SECONDS
            )

        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(EMBEDDING_MODEL, device=device)
        except Exception as e:  # noqa: BLE001
            self.logger.warning(
                "Offline embedding load failed (%s); retrying against the Hub", e
            )
            os.environ.pop("HF_HUB_OFFLINE", None)
            return SentenceTransformer(EMBEDDING_MODEL, device=device)

    def _provision_trading_layer(self, utils: dict, models: dict) -> dict:

        persistence = PersistenceManager(
            self.logger, data_dir=os.path.join(self.config.DATA_DIR, "trading")
        )

        trade_db_path = os.path.join(
            self.config.DATA_DIR, "trading", "trade_history.db"
        )
        post_mortem_repo = PostMortemRepository(
            logger=self.logger, db_path=trade_db_path
        )

        risk_manager = RiskManager(self.logger, self.config)

        configure_hf_hub_auth()

        brain_path = brain_store_path(
            self.config.DATA_DIR,
            self.config.CRYPTO_PAIR,
            self.config.TIMEFRAME,
        )

        self.logger.info(
            "  -> Connecting to ChromaDB vector memory at %s...", brain_path
        )
        chroma_client = chromadb.PersistentClient(path=brain_path)

        embed_backend = self.config.EMBEDDING_BACKEND
        embed_device = get_best_device() if embed_backend == "torch" else "cpu"
        self.logger.info(
            "  -> Loading embedding model ('%s') backend=%s device=%s...",
            EMBEDDING_MODEL, embed_backend, embed_device,
        )
        embedding_model = self._load_embedding_model(embed_device)
        self.logger.info("  -> Embedding model loaded successfully (backend=%s)", embed_backend)
        timeframe = self.config.TIMEFRAME
        timeframe_minutes = self.config.TIMEFRAME_MINUTES

        vector_memory = VectorMemoryService(
            self.logger,
            chroma_client,
            embedding_model=embedding_model,
            timeframe_minutes=timeframe_minutes,
        )
        exit_execution_context = build_exit_execution_context_from_config(
            self.config, timeframe
        )
        tightening_policy = StopLossTighteningPolicy.from_config(self.config)

        brain_service = TradingBrainService(
            self.logger,
            persistence,
            vector_memory,
            exit_execution_context=exit_execution_context,
            timeframe_minutes=timeframe_minutes,
            tightening_policy=tightening_policy,
            post_mortem_repo=post_mortem_repo,
            prompt_budget=utils["prompt_budget"],
            max_position_size=self.config.MAX_POSITION_SIZE,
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
            initial_capital=self.config.DEMO_QUOTE_CAPITAL,
        )
        statistics_service = TradingStatisticsService(self.logger, persistence)
        exit_monitor = ExitMonitor(self.config, timeframe, POSITION_UPDATE_INTERVAL, logger=self.logger)
        exit_monitor.validate()
        guard_pipeline = GuardPipeline(
            [
                ConfiguredSymbolGuard(),
                MaxPositionSizeGuard(),
            ]
        )
        self.logger.info(
            "Order guard pipeline active: %s", ", ".join(guard_pipeline.guard_names)
        )

        post_mortem_service = PostMortemService(
            logger=self.logger,
            model_manager=models["manager"],
            unified_parser=utils["parser"],
            repository=post_mortem_repo,
        )

        strategy = TradingStrategy(
            self.logger,
            persistence,
            brain_service,
            statistics_service,
            memory_service,
            risk_manager,
            self.config,
            PositionExtractor(),
            conditions_extractor=MarketConditionsExtractor(self.logger),
            tightening_policy=tightening_policy,
            guard_pipeline=guard_pipeline,
            post_mortem_service=post_mortem_service,
        )

        return {
            "strategy": strategy,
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
        self, apis: dict, rag: RagEngine, trading: dict, init_duration: float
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
        guards_count = (
            len(trading["strategy"].guard_pipeline.guard_names)
            if trading.get("strategy")
            else 0
        )

        summary_stats = {
            "Symbols mapped": f"{symbols_count:,}",
            "News articles indexed": f"{news_count:,}",
            "Primary AI provider": str(self.config.PROVIDER),
            "Vector memory active": "ChromaDB (bge-base-en-v1.5)",
            "Order guard rules": f"{guards_count}",
            "Trading pair / TF": f"{self.config.CRYPTO_PAIR} ({self.config.TIMEFRAME})",
        }
        self.logger.info(
            "Effective configuration: pair=%s timeframe=%s (%s min/candle) provider=%s chart_candles=%s candle_limit=%s",
            self.config.CRYPTO_PAIR,
            self.config.TIMEFRAME,
            self.config.TIMEFRAME_MINUTES,
            self.config.PROVIDER,
            self.config.AI_CHART_CANDLE_LIMIT,
            self.config.CANDLE_LIMIT,
        )
        print_summary_table(self.console, init_duration, summary_stats)

        dashboard_url = f"http://localhost:{self.config.DASHBOARD_PORT}"
        self.console.print()
        self.console.print(
            "  [dim]Keyboard commands:[/] [bold]'a'[/] force analysis  "
            "[bold]'d'[/] toggle dashboard  [bold]'h'[/] help  [bold]'q'[/] quit  "
            "[bold]'Shift+R'[/] reload",
        )
        self.console.print(
            f"  [bold green]Dashboard →[/] [link={dashboard_url}]{dashboard_url}[/]"
        )
        self.console.print()

    def _provision_dashboard_layer(
        self, infra: dict, utils: dict, analyzer: dict, trading: dict
    ) -> dict:

        force_analysis_event = asyncio.Event()
        connection_manager = ConnectionManager()

        dashboard_server = DashboardServer(
            brain_service=trading["brain_service"],
            vector_memory=trading["brain_service"].vector_memory
            if trading["brain_service"]
            else None,
            analysis_engine=analyzer["engine"],
            config=self.config,
            logger=self.logger,
            unified_parser=utils["parser"],
            persistence=trading["persistence"],
            exchange_manager=infra["exchange_manager"],
            host=self.config.DASHBOARD_HOST,
            port=self.config.DASHBOARD_PORT,
            post_mortem_repo=trading.get("post_mortem_repo"),
            connection_manager=connection_manager,
            cost_storage=analyzer["engine"].model_manager.cost_storage,
        )
        strategy: TradingStrategy = trading["strategy"]
        strategy.set_dashboard_state(dashboard_server.dashboard_state)
        dashboard_server.dashboard_state.venue_stop_provider = lambda view: strategy.dashboard_venue_stop(
            view, DEFAULT_RECONCILE_INTERVAL_SECONDS * VERIFICATION_FRESHNESS_FACTOR
        )

        return {
            "dashboard_server": dashboard_server,
            "dashboard_state": dashboard_server.dashboard_state,
            "force_analysis_event": force_analysis_event,
        }
