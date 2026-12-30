

import asyncio
import hashlib
import os
import re
import time as time_module
from collections import defaultdict
from collections.abc import Callable
from contextlib import asynccontextmanager, nullcontext

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

from src.config.loader import Config
from src.logger.market_log_context import MarketLogContext

from .client_ip import resolve_client_ip
from .console_archive import ConsoleArchive
from .console_buffer import ConsoleBuffer
from .docs import DOCS_ASSETS_DIR
from .log_stream import LogStreamManager
from .market_panel import MarketPanel
from .routers import brain, monitor, performance, settings, ws_router
from .routers.console import ConsoleRouter
from .stream import DashboardStream

NO_STORE_HEADERS = (
    "no-store, no-cache, must-revalidate, proxy-revalidate",
    "no-store",
)


class DashboardServer:
    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments
    MARKET_PATH_PATTERN = re.compile(r"^/m/[0-9a-f]{64}(?=/|$)")
    MARKET_REQUIRED_PREFIXES = ("/api/brain", "/api/monitor", "/api/performance", "/api/status")

    def __init__(
        self,
        markets: list[MarketPanel],
        config,
        logger,
        unified_parser=None,
        exchange_manager=None,
        *,
        host: str,
        port: int,
        cost_storage=None,
        log_archive: ConsoleArchive | None = None,
    ):
        if not markets:
            raise ValueError("DashboardServer requires at least one market panel")
        self.markets = list(markets)
        self.cost_storage = cost_storage
        self.config = config
        self.logger = logger
        self.unified_parser = unified_parser
        self.exchange_manager = exchange_manager
        self.host = host
        self.port = port
        self.server_task = None
        self._server = None
        self.started_at = time_module.time()
        self.reload_requester: Callable[[], str | None] | None = None
        self.market_guard: Callable[[Config], str | None] | None = None
        self.active_markets_provider: Callable[[], list[dict]] | None = None

        self.log_stream_manager = LogStreamManager()
        self.console_buffer = ConsoleBuffer(
            max_days=self.config.DASHBOARD_CONSOLE_RETENTION_DAYS,
            max_lines_per_day=self.config.DASHBOARD_CONSOLE_LINES_PER_DAY,
        )
        self.log_archive = log_archive

        self.app = self._create_app()

    def request_reload(self) -> str | None:

        requester = self.reload_requester
        if requester is None:
            return "Restart is unavailable: the running process registered no reload hook."
        return requester()

    def _resolve_log_archive(self) -> ConsoleArchive | None:

        if self.log_archive is not None:
            return self.log_archive
        logger_name = self.logger.name
        if not isinstance(logger_name, str) or not logger_name:
            return None
        return ConsoleArchive(
            self.config.LOG_DIR,
            logger_name,
            days=self.config.DASHBOARD_CONSOLE_RETENTION_DAYS,
            max_lines_per_day=self.config.DASHBOARD_CONSOLE_LINES_PER_DAY,
        )

    async def _seed_console_buffer(self) -> None:

        archive = self._resolve_log_archive()
        if archive is None:
            return
        try:
            loaded = await asyncio.to_thread(archive.load)
        except Exception as error:  # noqa: BLE001
            self.logger.warning("Console archive unavailable: %s", error)
            return
        await self.console_buffer.seed(loaded)

    def _create_app(self) -> FastAPI:

        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            print(f"DTO: Dashboard live at http://localhost:{self.port}")

            self.log_stream_manager.attach_to_logger(self.logger)
            _sid, _queue = self.log_stream_manager.handler.subscribe()
            _consumer_task = asyncio.create_task(
                self.console_buffer.consume_queue(_queue),
                name="console_buffer_consumer",
            )
            await self._seed_console_buffer()

            yield

            self.log_stream_manager.handler.unsubscribe(_sid)
            _consumer_task.cancel()
            try:
                await _consumer_task
            except asyncio.CancelledError:
                pass
            print("DTO: Dashboard shutting down...")

        app = FastAPI(title="LLM Trader Brain", lifespan=lifespan)

        app.add_middleware(GZipMiddleware, minimum_size=500)
        self._register_cache_and_security_middleware(app)
        heavy_requests = self._register_concurrency_middleware(app)
        request_counts = self._register_rate_limit_middleware(app)
        self._add_cors_middleware(app)
        self._wire_app_state(app, request_counts, heavy_requests)
        self._register_routers(app)
        self._register_pages(app)

        return app

    def _add_cors_middleware(self, app: FastAPI) -> None:

        enable_cors = self.config.DASHBOARD_ENABLE_CORS

        if enable_cors:
            allowed_origins = self.config.DASHBOARD_CORS_ORIGINS

            if not allowed_origins:
                print(
                    "WARNING: CORS enabled but no origins specified. CORS will effectively be disabled."
                )

            app.add_middleware(
                CORSMiddleware,
                allow_origins=allowed_origins,
                allow_credentials=False,
                allow_methods=["GET"],
                allow_headers=["*"],
            )

    def _wire_app_state(
        self,
        app: FastAPI,
        request_counts: dict[str, list[float]],
        heavy_requests: dict[str, float],
    ) -> None:

        app.state.markets = self.markets
        app.state.config = self.config
        app.state.logger = self.logger
        app.state.unified_parser = self.unified_parser
        app.state.exchange_manager = self.exchange_manager
        app.state.log_stream_manager = self.log_stream_manager
        app.state.request_counts = request_counts
        app.state.heavy_requests = heavy_requests

    def _market_guard(self, candidate: Config) -> str | None:

        guard = self.market_guard
        if guard is None:
            return None
        return guard(candidate)

    def _active_markets(self) -> list[dict]:

        provider = self.active_markets_provider
        if provider is None:
            return []
        return provider()

    @staticmethod
    def _market_model(panel: MarketPanel) -> str | None:

        engine = panel.analysis_engine
        if engine is None:
            return None
        manager = engine.model_manager
        if manager is None:
            return None
        try:
            _provider, model = manager.describe_provider_and_model(None, None)
        except Exception:  # noqa: BLE001
            return None
        return model if isinstance(model, str) else None

    def _market_position(self, panel: MarketPanel) -> dict | None:

        if panel.persistence is None:
            return None
        try:
            position = panel.persistence.load_position()
        except Exception:
            self.logger.warning("Market %s position unavailable", panel.market_id, exc_info=True)
            return None
        if not position:
            return None
        return {
            "side": position.direction,
            "entry_price": position.entry_price,
            "size": position.size,
        }

    @staticmethod
    def _market_profile(panel: MarketPanel) -> str:
        return panel.config.STRATEGY_PROFILE

    def _markets_payload(self) -> dict:

        multi = len(self.markets) > 1
        rows = []
        for panel in self.markets:
            next_check = panel.dashboard_state.next_check_utc
            rows.append({
                "market_id": panel.market_id,
                "pair": panel.config.CRYPTO_PAIR,
                "timeframe": panel.config.TIMEFRAME,
                "exchange": panel.config.MARKET.exchange,
                "provider": panel.config.PROVIDER,
                "strategy_profile": self._market_profile(panel),
                "label": panel.config.MARKET.label(),
                "model": self._market_model(panel),
                "next_check_utc": next_check.isoformat() if next_check is not None else None,
                "current_price": panel.dashboard_state.current_price,
                "position": self._market_position(panel),
                "analyses_per_day": 1440 / panel.config.TIMEFRAME_MINUTES,
                "path_prefix": f"/m/{panel.market_id}" if multi else "",
            })
        return {"markets": rows, "multi": multi}

    def _register_routers(self, app: FastAPI) -> None:

        multi = len(self.markets) > 1
        routers_by_market: dict[str, dict] = {}
        for panel in self.markets:
            brain_router = brain.BrainRouter(
                config=panel.config,
                logger=self.logger,
                dashboard_state=panel.dashboard_state,
                vector_memory=panel.vector_memory,
                unified_parser=self.unified_parser,
                persistence=panel.persistence,
                exchange_manager=self.exchange_manager,
                post_mortem_repo=panel.post_mortem_repo,
            )
            rag_engine = panel.analysis_engine.rag_engine if panel.analysis_engine else None
            monitor_router = monitor.MonitorRouter(
                config=panel.config,
                logger=self.logger,
                dashboard_state=panel.dashboard_state,
                analysis_engine=panel.analysis_engine,
                rag_engine=rag_engine,
                cost_storage=self.cost_storage,
            )
            performance_router = performance.PerformanceRouter(
                config=panel.config,
                logger=self.logger,
                dashboard_state=panel.dashboard_state,
                persistence=panel.persistence,
                exchange_manager=self.exchange_manager,
                account=panel.account,
            )
            websocket_router = ws_router.WebSocketRouter(
                config=panel.config,
                dashboard_state=panel.dashboard_state,
            )
            routers_by_market[panel.market_id] = {
                "brain": brain_router,
                "monitor": monitor_router,
                "performance": performance_router,
            }
            prefix = f"/m/{panel.market_id}" if multi else ""
            for router in (
                brain_router.router,
                monitor_router.router,
                performance_router.router,
                websocket_router.router,
            ):
                app.include_router(router, prefix=prefix)

        stream = DashboardStream(self.markets, routers_by_market, self.config, self.logger)
        self.dashboard_stream = stream
        app.state.dashboard_stream = stream
        for panel in self.markets:
            panel.dashboard_state.market_id = panel.market_id
            panel.dashboard_state.stream = stream
        app.add_api_websocket_route("/ws", stream.handle_websocket)

        settings_router = settings.SettingsRouter(
            logger=self.logger,
            started_at=self.started_at,
            reload_requester=self.request_reload,
            market_guard=self._market_guard,
            active_markets_provider=self._active_markets,
            trusted_networks=self.config.DASHBOARD_TRUSTED_NETWORKS,
        )
        app.include_router(settings_router.router)

        console_connections = ws_router.ConnectionManager(config=self.config)
        self.console_connections = console_connections
        console_router = ConsoleRouter(
            buffer=self.console_buffer,
            log_stream_handler=self.log_stream_manager.handler,
            logger=self.logger,
            connection_manager=console_connections,
            market_labels=self._console_market_labels(),
        )
        app.include_router(console_router.router)
        self._register_markets_route(app)
        if multi:
            self._register_market_required_routes(app)

    def _register_markets_route(self, app: FastAPI) -> None:

        @app.get("/api/markets")
        async def get_markets() -> dict:
            return self._markets_payload()

    def _console_market_labels(self) -> dict[str, str]:
        return {
            panel.market_id: MarketLogContext.identity(panel.config).label
            for panel in self.markets
        }

    def _register_market_required_routes(self, app: FastAPI) -> None:

        market_ids = [panel.market_id for panel in self.markets]

        async def market_required() -> JSONResponse:
            return JSONResponse(
                status_code=400,
                content={"detail": "market required", "markets": market_ids},
            )

        for prefix in self.MARKET_REQUIRED_PREFIXES:
            for path in (prefix, f"{prefix}/{{rest:path}}"):
                app.add_api_route(
                    path,
                    market_required,
                    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"],
                    include_in_schema=False,
                )

    def _register_pages(self, app: FastAPI) -> None:

        @app.get("/story", include_in_schema=False)
        async def story_page():
            story_url = self.config.DASHBOARD_STORY_URL
            if story_url:
                return RedirectResponse(story_url, status_code=301)
            return PlainTextResponse("Story page not configured", status_code=404)

        @app.get("/landing", include_in_schema=False)
        async def landing_page():
            landing_path = os.path.join(
                os.path.dirname(__file__), "static", "landing.html"
            )
            if os.path.exists(landing_path):
                return FileResponse(landing_path, media_type="text/html")
            return PlainTextResponse("Landing page not found", status_code=404)


        if DOCS_ASSETS_DIR.is_dir():
            app.mount(
                "/docs-assets",
                StaticFiles(directory=str(DOCS_ASSETS_DIR)),
                name="docs-assets",
            )

        static_dir = os.path.join(os.path.dirname(__file__), "static")
        if os.path.exists(static_dir):
            app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
        else:
            print(f"WARNING: Static directory not found at {static_dir}")


    async def start(self):

        if self.server_task and not self.server_task.done():
            return self.server_task

        config = uvicorn.Config(
            app=self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            loop="asyncio",
            ws="wsproto",
            proxy_headers=True,
            timeout_graceful_shutdown=5,
            forwarded_allow_ips=(
                "173.245.48.0/20,103.21.244.0/22,103.22.200.0/22,103.31.4.0/22,"
                "141.101.64.0/18,108.162.192.0/18,190.93.240.0/20,188.114.96.0/20,"
                "197.234.240.0/22,198.41.128.0/17,162.158.0.0/15,104.16.0.0/13,"
                "104.24.0.0/14,172.64.0.0/13,131.0.72.0/22,2400:cb00::/32,"
                "2606:4700::/32,2803:f800::/32,2405:b500::/32,2405:8100::/32,"
                "2a06:98c0::/29,2c0f:f248::/32"
            ),
        )
        self._server = uvicorn.Server(config)

        self._server.capture_signals = nullcontext  # type: ignore

        import logging as _logging

        for _name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            _uv_logger = _logging.getLogger(_name)
            _uv_logger.handlers = [_logging.NullHandler()]
            _uv_logger.propagate = False

        self.server_task = asyncio.create_task(self._run_server())
        return self.server_task

    async def _run_server(self):

        try:
            await self._server.serve()  # type: ignore[reportOptionalMemberAccess]
        except asyncio.CancelledError:
            pass

    async def stop(self):

        if not self._server and not self.server_task:
            return

        if self._server:
            self._server.should_exit = True

        if self.server_task and not self.server_task.done():
            try:
                await asyncio.wait_for(self.server_task, timeout=5.0)
            except TimeoutError:
                self.server_task.cancel()
                try:
                    await self.server_task
                except asyncio.CancelledError:
                    pass

        self._server = None
        self.server_task = None


    @staticmethod
    def _set_cache_headers(response, browser_policy, edge_policy):
        response.headers["Cache-Control"] = browser_policy
        response.headers["CDN-Cache-Control"] = edge_policy
        response.headers["Cloudflare-CDN-Cache-Control"] = edge_policy

    @staticmethod
    def _is_no_store_response(response):
        cache_control = response.headers.get("Cache-Control", "")
        edge_control = response.headers.get("Cloudflare-CDN-Cache-Control", "")
        return "no-store" in cache_control or "no-store" in edge_control

    @staticmethod
    def _normalized_path(path: str) -> str:
        match = DashboardServer.MARKET_PATH_PATTERN.match(path)
        if not match:
            return path
        remainder = path[match.end():]
        return remainder or "/"

    @staticmethod
    def _build_etag(request, response, path):
        path = DashboardServer._normalized_path(path)
        try:
            body = response.body
        except AttributeError:
            body = b""
        if body:
            digest = hashlib.sha256(body).hexdigest()
            return f'W/"{digest}"'

        if path.startswith("/api/"):
            bucket_seconds = 15
        elif path.endswith(".html") or path == "/":
            bucket_seconds = 30
        else:
            return None

        bucket = int(time_module.time() // bucket_seconds)
        seed = f"{path}?{request.url.query}|{bucket}|{response.headers.get('Content-Type', '')}"
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
        return f'W/"{digest}"'

    @staticmethod
    def _is_not_modified(if_none_match_header, etag):
        if not if_none_match_header or not etag:
            return False
        if if_none_match_header.strip() == "*":
            return True
        candidates = [part.strip() for part in if_none_match_header.split(",")]
        return etag in candidates

    @staticmethod
    def _is_static_asset(path):
        return path.endswith(
            (
                ".css",
                ".js",
                ".mjs",
                ".png",
                ".jpg",
                ".jpeg",
                ".svg",
                ".webp",
                ".ico",
                ".gif",
                ".woff",
                ".woff2",
                ".ttf",
                ".eot",
            )
        )

    @staticmethod
    def _page_cache_policies(path: str) -> tuple[str, str]:

        path = DashboardServer._normalized_path(path)
        if path == "/admin" or path.startswith("/admin/"):
            return NO_STORE_HEADERS
        return (
            "public, max-age=30, must-revalidate",
            "public, max-age=300, stale-while-revalidate=60, stale-if-error=600",
        )

    @staticmethod
    def _api_cache_policies(path, query_params):

        path = DashboardServer._normalized_path(path)

        if path == "/api/markets" or path.startswith("/api/settings/"):
            return NO_STORE_HEADERS

        if path.endswith(("/status/state", "/brain/position", "/brain/status")):
            return NO_STORE_HEADERS

        if path.endswith("/vectors") and query_params.get("query"):
            return NO_STORE_HEADERS

        if path.endswith("/status/countdown"):
            return (
                "public, max-age=5",
                "public, max-age=15, stale-while-revalidate=10, stale-if-error=60",
            )

        if path == "/api/performance/price":
            return (
                "public, max-age=300",
                "public, max-age=300, stale-while-revalidate=60, stale-if-error=600",
            )

        return (
            "public, max-age=15",
            "public, max-age=60, stale-while-revalidate=30, stale-if-error=300",
        )

    @staticmethod
    def _register_cache_and_security_middleware(app: FastAPI) -> None:


        @app.middleware("http")
        async def add_security_headers(request, call_next):
            response = await call_next(request)
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["X-XSS-Protection"] = "1; mode=block"

            if (
                request.url.scheme == "https"
                or request.headers.get("x-forwarded-proto") == "https"
            ):
                response.headers["Strict-Transport-Security"] = (
                    "max-age=31536000; includeSubDomains"
                )

            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            response.headers["Permissions-Policy"] = (
                "geolocation=(), microphone=(), camera=()"
            )

            csp = (
                "default-src 'self'; "
                "frame-ancestors 'none'; "
                "script-src 'self' https://cdn.jsdelivr.net https://unpkg.com "
                "https://*.cloudflare.com https://ajax.cloudflare.com "
                "https://static.cloudflareinsights.com; "
                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                "font-src 'self' https://fonts.gstatic.com; "
                "img-src 'self' data: https:; "
                "connect-src 'self' https://*.cloudflare.com https://unpkg.com "
                "https://cdn.jsdelivr.net;"
            )
            response.headers["Content-Security-Policy"] = csp
            path = DashboardServer._normalized_path(request.url.path)

            if request.method not in ("GET", "HEAD"):
                DashboardServer._set_cache_headers(response, *NO_STORE_HEADERS)
                return response

            if DashboardServer._is_static_asset(path):
                if request.query_params.get("v"):
                    DashboardServer._set_cache_headers(
                        response,
                        "public, max-age=31536000, immutable",
                        "public, max-age=31536000, stale-while-revalidate=86400, stale-if-error=604800",
                    )
                else:
                    DashboardServer._set_cache_headers(
                        response,
                        "public, max-age=3600",
                        "public, max-age=86400, stale-while-revalidate=3600, stale-if-error=86400",
                    )
            elif path.startswith("/api/"):
                browser_policy, edge_policy = DashboardServer._api_cache_policies(
                    path, request.query_params
                )
                DashboardServer._set_cache_headers(
                    response,
                    browser_policy,
                    edge_policy,
                )
            elif path.endswith(".html") or path == "/" or path == "/admin" or path.startswith("/admin/"):
                DashboardServer._set_cache_headers(
                    response,
                    *DashboardServer._page_cache_policies(path),
                )

            if (
                request.method in ("GET", "HEAD")
                and response.status_code == 200
                and not DashboardServer._is_static_asset(path)
                and not DashboardServer._is_no_store_response(response)
                and (path.startswith("/api/") or path.endswith(".html") or path == "/")
            ):
                etag = response.headers.get("ETag") or DashboardServer._build_etag(
                    request, response, path
                )
                if etag:
                    response.headers["ETag"] = etag
                    if DashboardServer._is_not_modified(request.headers.get("if-none-match"), etag):
                        headers = dict(response.headers)
                        headers.pop("content-length", None)
                        return Response(status_code=304, headers=headers)
            return response

    HEAVY_PATH_PREFIXES = (
        "/api/brain",
        "/api/performance/price",
        "/api/console",
        "/api/monitor/news",
        "/api/monitor/last_",
    )
    MAX_CONCURRENT_HEAVY = 50
    HEAVY_TIMEOUT_SECONDS = 20.0


    @staticmethod
    def _is_heavy_path(path: str) -> bool:

        return DashboardServer._normalized_path(path).startswith(DashboardServer.HEAVY_PATH_PREFIXES)

    @staticmethod
    def _register_concurrency_middleware(app: FastAPI) -> dict[str, float]:

        state: dict[str, float] = {"active": 0, "timeout_s": DashboardServer.HEAVY_TIMEOUT_SECONDS}

        @app.middleware("http")
        async def concurrency_middleware(request, call_next):
            if not DashboardServer._is_heavy_path(request.url.path):
                return await call_next(request)

            if state["active"] >= DashboardServer.MAX_CONCURRENT_HEAVY:
                return JSONResponse(
                    status_code=503,
                    content={"error": "Server busy. Try again later."},
                    headers={"Retry-After": "1"},
                )

            state["active"] += 1
            try:
                if request.method in ("GET", "HEAD"):
                    try:
                        return await asyncio.wait_for(
                            call_next(request), timeout=state["timeout_s"]
                        )
                    except TimeoutError:
                        return JSONResponse(
                            status_code=504,
                            content={"error": "Request timed out. Try again later."},
                            headers={"Retry-After": "1"},
                        )
                return await call_next(request)
            finally:
                state["active"] -= 1

        return state


    @staticmethod
    def _register_rate_limit_middleware(app: FastAPI) -> dict[str, list[float]]:

        request_counts: defaultdict[str, list[float]] = defaultdict(list)
        rate_limit = 300
        write_rate_limit = 30
        write_suffix = "#write"
        rate_window = 60
        max_unique_ips = (
            10000
        )

        state = {"last_cleanup_time": 0.0}
        cleanup_interval = 10.0

        @app.middleware("http")
        async def rate_limit_middleware(request, call_next):
            path = DashboardServer._normalized_path(request.url.path)
            if path.startswith(
                "/static"
            ) or not path.startswith("/api"):
                return await call_next(request)

            current_time = time_module.monotonic()

            if len(request_counts) > max_unique_ips:
                if current_time - state["last_cleanup_time"] > cleanup_interval:
                    keys_to_remove = [
                        key
                        for key, timestamps in request_counts.items()
                        if not timestamps or current_time - timestamps[-1] > rate_window
                    ]
                    for key in keys_to_remove:
                        del request_counts[key]
                    state["last_cleanup_time"] = current_time

                while len(request_counts) > max_unique_ips:
                    try:
                        oldest_ip = next(iter(request_counts))
                        del request_counts[oldest_ip]
                    except StopIteration:
                        break

            direct_ip = request.client.host if request.client else "unknown"
            client_ip = resolve_client_ip(
                direct_ip, request.headers.get("cf-connecting-ip")
            )
            is_write = request.method not in ("GET", "HEAD")
            bucket_key = f"{client_ip}{write_suffix}" if is_write else client_ip
            bucket_limit = write_rate_limit if is_write else rate_limit

            if bucket_key in request_counts:
                request_counts[bucket_key] = [
                    t
                    for t in request_counts[bucket_key]
                    if current_time - t < rate_window
                ]

            if len(request_counts[bucket_key]) >= bucket_limit:
                retry_after = max(
                    1,
                    int(rate_window - (current_time - request_counts[bucket_key][0])) + 1,
                )
                return JSONResponse(
                    status_code=429,
                    content={"error": "Rate limit exceeded. Try again later."},
                    headers={"Retry-After": str(retry_after)},
                )
            request_counts[bucket_key].append(current_time)
            return await call_next(request)
        return request_counts
