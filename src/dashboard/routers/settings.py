import asyncio
import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config.settings_editor import SettingsEditor, SettingsError
from src.dashboard.docs import DocsLibrary

TRUSTED_NETWORKS = (ipaddress.ip_network("10.0.0.0/24"),)
Address = ipaddress.IPv4Address | ipaddress.IPv6Address


class ConfigUpdate(BaseModel):
    section: str = Field(..., min_length=1, max_length=64)
    key: str = Field(..., min_length=1, max_length=128)
    value: str = Field(..., max_length=4000)


class ConfigUpdateRequest(BaseModel):
    etag: str = Field(..., min_length=64, max_length=64)
    updates: list[ConfigUpdate] = Field(..., min_length=1, max_length=200)


class KeyUpdateRequest(BaseModel):
    etag: str | None = None
    key: str = Field(..., min_length=1, max_length=128)
    value: str = Field(..., max_length=4096)


class SettingsRouter:
    def __init__(
        self,
        logger,
        settings_editor: SettingsEditor | None = None,
        docs_library: DocsLibrary | None = None,
        started_at: float | None = None,
        reload_requester: Callable[[], str | None] | None = None,
    ):
        self.router = APIRouter(prefix="/api/settings", tags=["settings"])
        self.settings_editor = settings_editor or SettingsEditor(logger=logger)
        self.docs_library = docs_library or DocsLibrary()
        self.started_at = started_at
        self.reload_requester = reload_requester

        self.router.add_api_route("/status", self.get_status, methods=["GET"])
        self.router.add_api_route(
            "/config", self.get_config, methods=["GET"], response_model=None
        )
        self.router.add_api_route(
            "/config", self.update_config, methods=["POST"], response_model=None
        )
        self.router.add_api_route(
            "/keys", self.get_keys, methods=["GET"], response_model=None
        )
        self.router.add_api_route(
            "/keys", self.update_key, methods=["POST"], response_model=None
        )
        self.router.add_api_route(
            "/keys/init", self.init_keys, methods=["POST"], response_model=None
        )
        self.router.add_api_route(
            "/reload", self.reload, methods=["POST"], response_model=None
        )
        self.router.add_api_route(
            "/docs/{slug}", self.get_doc, methods=["GET"], response_model=None
        )

    async def get_status(self, request: Request) -> dict:
        return {
            "local": self._client_is_local(request),
            "docs": self.docs_library.nav(),
            "started_at": self.started_at,
        }

    async def get_config(self, request: Request) -> dict | JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        try:
            return await asyncio.to_thread(self.settings_editor.read_config)
        except SettingsError as exc:
            return self._error(exc.status, str(exc), exc.section, exc.key)

    async def update_config(
        self,
        body: ConfigUpdateRequest,
        request: Request,
    ) -> dict | JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        updates: list[dict[str, str]] = [
            {
                "section": update.section,
                "key": update.key,
                "value": update.value,
            }
            for update in body.updates
        ]
        try:
            return await asyncio.to_thread(
                self.settings_editor.update_config,
                body.etag,
                updates,
            )
        except SettingsError as exc:
            return self._error(exc.status, str(exc), exc.section, exc.key)

    async def get_keys(self, request: Request) -> dict | JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        try:
            return await asyncio.to_thread(self.settings_editor.read_keys)
        except SettingsError as exc:
            return self._error(exc.status, str(exc), exc.section, exc.key)

    async def update_key(
        self,
        body: KeyUpdateRequest,
        request: Request,
    ) -> dict | JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        try:
            return await asyncio.to_thread(
                self.settings_editor.update_key,
                body.etag,
                body.key,
                body.value,
            )
        except SettingsError as exc:
            return self._error(exc.status, str(exc), exc.section, exc.key)

    async def init_keys(self, request: Request) -> dict | JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        try:
            return await asyncio.to_thread(self.settings_editor.create_keys_file)
        except SettingsError as exc:
            return self._error(exc.status, str(exc), exc.section, exc.key)

    async def get_doc(self, slug: str) -> dict | JSONResponse:
        document = self.docs_library.render(slug)
        if document is None:
            return self._error(404, "Document not found.")
        return document

    async def reload(self, request: Request) -> JSONResponse:
        denied = self._denied(request)
        if denied is not None:
            return denied
        if self.reload_requester is None:
            return self._error(503, "Restart is unavailable in this process.")
        reason = self.reload_requester()
        if reason is not None:
            return self._error(409, reason)
        return JSONResponse(status_code=202, content={"restarting": True})

    @staticmethod
    def _parse_address(value: str) -> Address | None:

        if not value:
            return None
        normalized = value.strip().lower()
        if normalized == "localhost":
            normalized = "127.0.0.1"
        candidate = normalized.split("%", 1)[0]
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            return None
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            return address.ipv4_mapped
        return address

    @staticmethod
    def _is_trusted_address(value: str) -> bool:

        address = SettingsRouter._parse_address(value)
        if address is None:
            return False
        if address.is_loopback:
            return True
        return any(address in network for network in TRUSTED_NETWORKS)

    @classmethod
    def _host_is_trusted(cls, host_header: str) -> bool:

        if not host_header:
            return False
        try:
            host = urlsplit(f"//{host_header}").hostname or ""
        except ValueError:
            return False
        if not host:
            return False
        if host.lower() == socket.gethostname().lower():
            return True
        return cls._is_trusted_address(host)

    @staticmethod
    def _same_origin(origin: str, host_header: str) -> bool:

        if not origin:
            return True
        try:
            origin_host = urlsplit(origin).hostname or ""
            host = urlsplit(f"//{host_header}").hostname or ""
        except ValueError:
            return False
        if not origin_host or not host:
            return False
        return origin_host.lower() == host.lower()

    def _client_is_local(self, request: Request) -> bool:
        if request.headers.get("cf-connecting-ip"):
            return False
        if request.headers.get("forwarded"):
            return False
        hops = [
            hop.strip()
            for header in ("x-forwarded-for", "x-real-ip")
            for hop in request.headers.get(header, "").split(",")
            if hop.strip()
        ]
        if any(not self._is_trusted_address(hop) for hop in hops):
            return False
        client = request.client.host if request.client else ""
        if not self._is_trusted_address(client):
            return False
        host_header = request.headers.get("host", "")
        if not self._host_is_trusted(host_header):
            return False
        if not self._same_origin(request.headers.get("origin", ""), host_header):
            return False
        return self._same_origin(request.headers.get("referer", ""), host_header)

    def _denied(self, request: Request) -> JSONResponse | None:
        if self._client_is_local(request):
            return None
        return self._error(
            403,
            "Settings are available only from this machine or its WireGuard network.",
        )

    @staticmethod
    def _error(
        status: int,
        message: str,
        section: str | None = None,
        key: str | None = None,
    ) -> JSONResponse:
        payload: dict[str, str] = {"error": message}
        if section is not None:
            payload["section"] = section
        if key is not None:
            payload["key"] = key
        return JSONResponse(status_code=status, content=payload)
