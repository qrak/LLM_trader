
from typing import Any

import httpx
from openai import AsyncOpenAI

from src.logger.logger import Logger
from src.platforms.ai_providers.base import BaseAIClient, CommandCodeRequestPacer


class OpenAICompatibleClient(BaseAIClient):
    USER_AGENT = "llm-trader/1.0"

    def __init__(
        self,
        api_key: str | None,
        base_url: str,
        logger: Logger,
        default_headers: dict[str, str] | None = None,
        retry_timeframe: str | None = None,
        retry_on_empty: bool = False,
        request_pacer: CommandCodeRequestPacer | None = None,
    ) -> None:
        super().__init__(logger, retry_timeframe, request_pacer=request_pacer)
        self.api_key = api_key
        self.base_url = base_url
        self.default_headers = default_headers or {}
        self.retry_on_empty = retry_on_empty
        self._known_unsupported_params.add("openrouter_reasoning_effort")

    def _build_client(self) -> AsyncOpenAI:

        return AsyncOpenAI(
            api_key=self.api_key or "not-needed",
            base_url=self.base_url,
            default_headers=self.default_headers,
            timeout=httpx.Timeout(connect=30.0, read=600.0, write=600.0, pool=600.0),
            max_retries=0,
        )

    def _split_config(self, model_config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:

        config = dict(model_config)
        top_k = config.pop("top_k", None)
        return config, ({"extra_body": {"top_k": top_k}} if top_k is not None else {})
