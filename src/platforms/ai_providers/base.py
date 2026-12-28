
import asyncio
import json
import re
from abc import ABC
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any

import httpx

from src.logger.logger import Logger
from src.logger.market_log_context import MarketLogContext
from src.utils.decorators import ApiCallTrace, retry_api_call_default

from .response_models import ChatResponseModel, ChoiceModel, MessageModel, UsageModel


class CommandCodeRequestPacer:
    PROVIDER = "commandcode"
    MIN_INTERVAL_SECONDS = 0.1

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._last_started_at: float | None = None

    async def wait_for_slot(self) -> tuple[int, int]:
        entered_at = monotonic()
        async with self._lock:
            previous_started_at = self._last_started_at
            while previous_started_at is not None:
                remaining = previous_started_at + self.MIN_INTERVAL_SECONDS - monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(remaining)
            started_at = monotonic()
            self._last_started_at = started_at
        queue_ms = max(0, round((started_at - entered_at) * 1000))
        interval_ms = -1
        if previous_started_at is not None:
            interval_ms = max(0, round((started_at - previous_started_at) * 1000))
        return queue_ms, interval_ms


class BaseAIClient(ABC):
    def __init__(
        self,
        logger: Logger,
        retry_timeframe: str | None = None,
        request_pacer: CommandCodeRequestPacer | None = None,
    ) -> None:
        self.logger = logger
        self.retry_timeframe = retry_timeframe
        self.request_pacer = request_pacer
        self._rejected_usage_handler: Callable[[ChatResponseModel, str], Awaitable[None]] | None = None
        self.api_key: str | None = None
        self._client: Any = None
        self._known_unsupported_params = {"thinking_budget", "thinking_config", "freq_penalty", "pres_penalty"}

    async def __aenter__(self):

        await self._initialize_client()
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):

        await self.close()

    @retry_api_call_default
    async def chat_completion(
        self, model: str, messages: list[dict[str, Any]], model_config: dict[str, Any]
    ) -> ChatResponseModel | None:

        return await self._chat(model, self._prepare_messages(messages), model_config)

    async def _chat(
        self, model: str, messages: list[dict[str, Any]], model_config: dict[str, Any]
    ) -> ChatResponseModel | None:

        client = self._ensure_client()
        try:
            model = await self._resolve_model(client, model)
            config, extra_kwargs = self._split_config(model_config)
            self.logger.debug("Sending request to %s with model: %s", type(self).__name__, model)
            response = await self._execute_with_param_retry(
                client.chat.completions.create,
                config,
                model=model,
                messages=messages,
                **extra_kwargs,
            )
            return self.convert_pydantic_response(response)
        except Exception as e:  # noqa: BLE001
            self.logger.error(
                "Error during %s request: %s: %s",
                type(self).__name__,
                self._exception_label(e),
                self._sanitize_error_message(str(e)),
            )
            return self._handle_exception(e)

    def _prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:

        return messages

    async def _resolve_model(self, client: Any, model: str) -> str:  # noqa: ARG002

        return model

    def _split_config(self, model_config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:

        return model_config, {}

    def _build_client(self) -> Any:

        raise NotImplementedError(f"{type(self).__name__} does not build an OpenAI SDK client")

    def set_rejected_usage_handler(
        self, handler: Callable[[ChatResponseModel, str], Awaitable[None]]
    ) -> None:
        self._rejected_usage_handler = handler

    async def _record_rejected_usage(self, response: ChatResponseModel, model: str) -> None:
        if self._rejected_usage_handler is None or response.usage is None:
            return
        await self._rejected_usage_handler(response, model)

    async def _initialize_client(self) -> None:

        self._client = self._build_client()

    def _ensure_client(self) -> Any:

        if not self._client:
            self._client = self._build_client()
        return self._client

    async def close(self) -> None:

        client = self._client
        if not client:
            return
        try:
            self.logger.debug("Closing %s SDK session", type(self).__name__)
            await client.close()
        finally:
            self._client = None

    def _sanitize_error_message(self, message: str) -> str:

        sanitized = message
        if self.api_key and len(self.api_key) > 5:
            sanitized = sanitized.replace(self.api_key, "[REDACTED_API_KEY]")
        sanitized = re.sub(r"(https?://\S+?)\?\S+", r"\1?[REDACTED]", sanitized)

        return sanitized

    @staticmethod
    def _exception_label(exception: Exception) -> str:

        cause = getattr(exception, "__cause__", None) or getattr(exception, "__context__", None)
        cause_name = type(cause).__name__ if cause is not None else "unknown"
        return f"{type(exception).__name__} cause={cause_name}"

    @staticmethod
    def _status_code(exception: Exception) -> int | None:

        status = getattr(exception, "status_code", None)
        if status is None:
            status = getattr(getattr(exception, "response", None), "status_code", None)
        return status if isinstance(status, int) else None

    def handle_common_errors(self, exception: Exception) -> ChatResponseModel | None:

        error_message_raw = str(exception)
        error_message_lower = error_message_raw.lower()
        status = self._status_code(exception)

        error_message_sanitized = self._sanitize_error_message(error_message_raw)

        if (
            "context_length_exceeded" in error_message_lower
            or "maximum context length" in error_message_lower
            or "prompt is too long" in error_message_lower
            or re.search(r"input token count.*exceeds", error_message_lower)
            or re.search(r"context (?:length|window)|too many tokens", error_message_lower)
        ):
            self.logger.error(
                "Prompt exceeds the model context: %s. Lower [prompt_budget] request_max_tokens or choose a model with a larger window.",
                error_message_sanitized,
            )
            return ChatResponseModel.from_error(f"context_length: {error_message_sanitized}")
        if status == 429 or "quota" in error_message_lower or "rate limit" in error_message_lower or (
            "resource_exhausted" in error_message_lower
        ):
            self.logger.error("Rate limit or quota exceeded: %s", error_message_sanitized)
            return ChatResponseModel.from_error(f"rate_limit: {error_message_sanitized}")
        if status in (401, 403) or "authentication" in error_message_lower or "api key" in error_message_lower or (
            "invalid_api_key" in error_message_lower
        ):
            self.logger.error("Authentication error: %s", error_message_sanitized)
            return ChatResponseModel.from_error(f"authentication: {error_message_sanitized}")
        if isinstance(exception, httpx.TimeoutException) or "timeout" in error_message_lower or (
            "timed out" in error_message_lower
        ):
            cause = exception.__cause__ or exception
            self.logger.error("Timeout error: %s (%s)", error_message_sanitized, type(cause).__name__)
            return ChatResponseModel.from_error(f"timeout: {error_message_sanitized}")
        if status in (500, 502, 503, 504, 529) or "503" in error_message_raw or "overloaded" in error_message_lower or (
            "unavailable" in error_message_lower
        ):
            self.logger.warning("Service unavailable/overloaded: %s", error_message_sanitized)
            return ChatResponseModel.from_error(f"overloaded: {error_message_sanitized}")
        if isinstance(exception, (httpx.TransportError, OSError)) or "connection" in error_message_lower or (
            "econnreset" in error_message_lower
        ):
            self.logger.error("Connection error: %s", error_message_sanitized)
            return ChatResponseModel.from_error(f"connection: {error_message_sanitized}")
        return None

    def _handle_exception(self, exception: Exception) -> ChatResponseModel | None:

        result = self.handle_common_errors(exception)
        if result:
            return result
        self.logger.error("Unhandled %s error: %s", type(self).__name__, self._sanitize_error_message(str(exception)))
        return None

    def convert_pydantic_response(self, response: Any) -> ChatResponseModel:

        if response is None:
            return ChatResponseModel.from_error("Empty response from SDK")

        inner = response
        provider_error = getattr(inner, "error", None)
        error_text = (
            self._sanitize_error_message(
                json.dumps(provider_error) if isinstance(provider_error, dict) else str(provider_error)
            )
            if provider_error else None
        )

        try:
            choices_data = []
            for choice in (inner.choices or []):
                try:
                    role = choice.message.role
                except AttributeError:
                    role = "assistant"

                try:
                    content = choice.message.content
                except AttributeError:
                    content = ""
                if content is None:
                    content = ""

                try:
                    finish_reason = choice.finish_reason
                except AttributeError:
                    finish_reason = None

                choices_data.append(
                    ChoiceModel(
                        message=MessageModel(role=role, content=content),
                        finish_reason=finish_reason
                    )
                )

            try:
                usage_obj = inner.usage
            except AttributeError:
                usage_obj = None

            usage_model = None
            if usage_obj:
                try:
                    prompt = usage_obj.prompt_tokens or 0
                except AttributeError:
                    prompt = 0
                try:
                    completion = usage_obj.completion_tokens or 0
                except AttributeError:
                    completion = 0
                try:
                    total = usage_obj.total_tokens or 0
                except AttributeError:
                    total = 0
                cache_read_tokens, cache_write_tokens, cache_reported = self._cache_tokens(usage_obj)
                usage_model = UsageModel(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    total_tokens=total,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    cache_reported=cache_reported,
                    reported_cost=self._reported_cost(usage_obj),
                )

            try:
                resp_id = inner.id
            except AttributeError:
                resp_id = None

            try:
                resp_model = inner.model
            except AttributeError:
                resp_model = None

            return ChatResponseModel(
                choices=choices_data,
                usage=usage_model,
                id=resp_id,
                model=resp_model,
                error=error_text,
            )
        except (AttributeError, TypeError) as e:
            self.logger.error("Failed to create response model: %s", e)
            return ChatResponseModel.from_error(f"Response creation error: {e}")

    @staticmethod
    def _reported_cost(usage_obj: Any) -> float | None:

        for candidate in (
            BaseAIClient._usage_field(BaseAIClient._usage_field(usage_obj, "opencode"), "allowance"),
            BaseAIClient._usage_field(usage_obj, "cost"),
        ):
            try:
                value = float(candidate)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    @staticmethod
    def _cache_tokens(usage_obj: Any) -> tuple[int, int, bool]:

        go_tokens = BaseAIClient._usage_field(BaseAIClient._usage_field(usage_obj, "opencode"), "tokens")
        go_write_5m = BaseAIClient._usage_field(go_tokens, "cache_write_5m")
        go_write_1h = BaseAIClient._usage_field(go_tokens, "cache_write_1h")
        go_write = (
            BaseAIClient._token_count(go_write_5m) + BaseAIClient._token_count(go_write_1h)
            if go_write_5m is not None or go_write_1h is not None else None
        )
        details = BaseAIClient._usage_field(usage_obj, "prompt_tokens_details")
        candidates = (
            (
                BaseAIClient._usage_field(details, "cached_tokens"),
                BaseAIClient._usage_field(details, "cache_write_tokens"),
            ),
            (
                BaseAIClient._usage_field(go_tokens, "cache_read"),
                go_write,
            ),
            (BaseAIClient._usage_field(usage_obj, "prompt_cache_hit_tokens"), None),
            (
                BaseAIClient._usage_field(usage_obj, "cache_read_input_tokens"),
                BaseAIClient._usage_field(usage_obj, "cache_creation_input_tokens"),
            ),
            (BaseAIClient._usage_field(usage_obj, "cached_content_token_count"), None),
        )
        reported = False
        for read, write in candidates:
            if read is not None or write is not None:
                reported = True
            read_tokens = BaseAIClient._token_count(read)
            write_tokens = BaseAIClient._token_count(write)
            if read_tokens or write_tokens:
                return read_tokens, write_tokens, True
        return 0, 0, reported

    @staticmethod
    def _token_count(value: Any) -> int:

        try:
            count = int(value)
        except (TypeError, ValueError):
            return 0
        return max(0, count)

    @staticmethod
    def _usage_field(source: Any, name: str) -> Any:

        if isinstance(source, dict):
            return source.get(name)
        if source is None:
            return None
        value = getattr(source, name, None)
        if value is None:
            extra = getattr(source, "model_extra", None)
            if isinstance(extra, dict):
                value = extra.get(name)
        return value

    def _detect_unsupported_param(self, error_msg: str) -> str | None:

        match = re.search(r"unexpected keyword argument '(\w+)'", error_msg)
        if match:
            return match.group(1)
        match = re.search(
            r"(?:unknown|unsupported|invalid) (?:parameter|argument)[:\s]+['\"]?(\w+)['\"]?", error_msg, re.IGNORECASE
        )
        if match:
            return match.group(1)
        match = re.search(r"Additional properties are not allowed \('(\w+)' was unexpected\)", error_msg)
        if match:
            return match.group(1)
        return None

    async def _execute_with_param_retry(
        self,
        func: Callable[..., Any],
        config: dict[str, Any],
        **fixed_args: Any
    ) -> Any:

        current_config = {k: v for k, v in config.items() if k not in self._known_unsupported_params}
        rejected_params = set()
        max_retries = 3
        pacer = self.request_pacer
        trace = ApiCallTrace.current() if pacer is not None else None
        if pacer is not None and trace is None:
            trace = ApiCallTrace()
        model = str(fixed_args.get("model", "unknown"))
        market = self._market_label() if pacer is not None else "system"

        for retry_index in range(max_retries + 1):
            queue_ms = 0
            interval_ms = -1
            attempt = retry_index + 1
            if pacer is not None:
                assert trace is not None
                queue_ms, interval_ms = await pacer.wait_for_slot()
                attempt = trace.next_attempt()
                self._log_attempt_start(pacer, trace, attempt, model, market, interval_ms, queue_ms)
            started_at = monotonic()
            try:
                response = await func(**fixed_args, **current_config)
            except asyncio.CancelledError as e:
                if pacer is not None:
                    assert trace is not None
                    self._log_attempt_result(
                        pacer, trace, attempt, model, market, interval_ms, queue_ms,
                        self._elapsed_ms(started_at), e,
                    )
                raise
            except Exception as e:
                if pacer is not None:
                    assert trace is not None
                    self._log_attempt_result(
                        pacer, trace, attempt, model, market, interval_ms, queue_ms,
                        self._elapsed_ms(started_at), e,
                    )
                if retry_index == max_retries:
                    raise

                error_msg = str(e)
                bad_param = self._detect_unsupported_param(error_msg)

                if bad_param and bad_param in current_config:
                    self.logger.warning("Parameter '%s' not supported by provider/model. Retrying without it (Attempt %s/%s)", bad_param, retry_index + 1, max_retries)
                    rejected_params.add(bad_param)
                    current_config = {k: v for k, v in current_config.items() if k not in rejected_params}
                    continue

                raise
            if pacer is not None:
                assert trace is not None
                self._log_attempt_result(
                    pacer, trace, attempt, model, market, interval_ms, queue_ms,
                    self._elapsed_ms(started_at), None,
                )
            return response

    @staticmethod
    def _elapsed_ms(started_at: float) -> int:
        return max(0, round((monotonic() - started_at) * 1000))

    @staticmethod
    def _market_label() -> str:
        identity = MarketLogContext.current()
        return identity.label if identity is not None else "system"

    def _attempt_error_fields(self, error: BaseException) -> tuple[str, str, str]:
        if isinstance(error, asyncio.CancelledError):
            return "cancelled", type(error).__name__, "unknown"
        status = self._status_code(error) if isinstance(error, Exception) else None
        cause = error.__cause__ or error.__context__
        cause_name = type(cause).__name__ if cause is not None else "unknown"
        if status is not None:
            error_token = str(status)
        elif cause is not None:
            error_token = cause_name
        else:
            error_token = type(error).__name__
        return error_token, type(error).__name__, cause_name

    def _log_attempt_start(
        self, pacer: CommandCodeRequestPacer, trace: ApiCallTrace, attempt: int, model: str,
        market: str, interval_ms: int, queue_ms: int,
    ) -> None:
        self.logger.info(
            "Provider attempt start: provider=%s call_id=%s attempt=%d model=%s market='%s' "
            "interval_ms=%d queue_ms=%d",
            pacer.PROVIDER, trace.call_id, attempt, model, market, interval_ms, queue_ms,
        )

    def _log_attempt_result(
        self, pacer: CommandCodeRequestPacer, trace: ApiCallTrace, attempt: int, model: str,
        market: str, interval_ms: int, queue_ms: int, attempt_ms: int, error: BaseException | None,
    ) -> None:
        if error is None:
            outcome, error_token, result_class, cause = "ok", "none", "success", "none"
        else:
            outcome = "error"
            error_token, result_class, cause = self._attempt_error_fields(error)
        self.logger.info(
            "Provider attempt: provider=%s call_id=%s attempt=%d model=%s market='%s' "
            "interval_ms=%d queue_ms=%d attempt_ms=%d outcome=%s error=%s result_class=%s cause=%s",
            pacer.PROVIDER, trace.call_id, attempt, model, market, interval_ms, queue_ms,
            attempt_ms, outcome, error_token, result_class, cause,
        )

    def create_response(
        self,
        content: str,
        role: str = "assistant",
        usage: UsageModel | None = None,
        model: str | None = None,
        response_id: str | None = None
    ) -> ChatResponseModel:

        return ChatResponseModel.from_content(
            content=content,
            role=role,
            usage=usage,
            model=model,
            response_id=response_id
        )
