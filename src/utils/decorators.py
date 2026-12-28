
import asyncio
import functools
import json
import random
import socket
import time
import traceback
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ClassVar

import aiodns
import aiohttp
import ccxt
import httpx

from src.utils.timeframe_validator import TimeframeValidator

_RATE_LIMIT_PHRASES = {
    "too many requests", "rate limit", "429", "ratelimit",
    "ddos protection", "system-level rate limit exceeded"
}

_NETWORK_EXCEPTIONS = (
    ccxt.NetworkError, ccxt.RequestTimeout, ccxt.DDoSProtection, ccxt.RateLimitExceeded,
    ccxt.OperationFailed,
    TimeoutError, ConnectionResetError, aiohttp.ClientConnectorError, aiohttp.ClientOSError,
    asyncio.TimeoutError, socket.gaierror, OSError, aiodns.error.DNSError,
    httpx.TransportError
)

_TRANSIENT_ERROR_PREFIXES = ("connection:", "timeout:", "overloaded:", "rate_limit:")
_DEADLINE_MARGIN_SECONDS = 900.0
_OFFLINE_INITIAL_DELAY = 60.0
_OFFLINE_BACKOFF_FACTOR = 4.0
_TRUNCATED_FINISH_REASONS = {"length", "max_tokens"}
_FILTERED_FINISH_REASONS = {"content_filter", "safety"}
_INTERRUPTED_FINISH_REASONS = {"insufficient_system_resource", "aborted"}
_META_PAYLOAD_KEYS = {"type", "response_format", "format"}


def _add_jitter(delay: float) -> float:

    return delay * (0.75 + random.random() * 0.5)


class ApiCallTrace:
    _current: ClassVar[ContextVar["ApiCallTrace | None"]] = ContextVar(
        "llm_trader_api_call_trace", default=None
    )

    def __init__(self) -> None:
        self.call_id = uuid.uuid4().hex[:12]
        self._next_attempt = 1

    @classmethod
    def current(cls) -> "ApiCallTrace | None":
        return cls._current.get()

    @classmethod
    @contextmanager
    def scope(cls) -> Iterator["ApiCallTrace"]:
        trace = cls()
        token = cls._current.set(trace)
        try:
            yield trace
        finally:
            cls._current.reset(token)

    def next_attempt(self) -> int:
        attempt = self._next_attempt
        self._next_attempt += 1
        return attempt


class _RetryContext:
    def __init__(self, instance, func, args, kwargs, max_retries, initial_delay, backoff_factor, max_delay):
        self.logger = instance.logger
        pair = kwargs.get("pair") or (args[0] if args else None)
        self.pair = pair if isinstance(pair, str) else None
        self.class_name = instance.__class__.__name__
        self.func_name = func.__name__
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay
        self.attempt = 0
        self.delay = initial_delay

    def _format_prefix(self) -> str:

        return f"{self.pair + ' - ' if self.pair else ''}"

    def _should_continue_retrying(self) -> bool:

        self.attempt += 1
        return self.max_retries == -1 or self.attempt <= self.max_retries

    def _log_failure(self, error_type: str, error: Exception):

        prefix = self._format_prefix()
        self.logger.error(
            f"{prefix}Function {self.class_name}.{self.func_name} failed after {self.max_retries} retries. "
            f"Last error: {error_type} - {error}")

    async def _handle_retryable_error(self, template: str, error: Exception, error_type: str | None = None) -> bool:

        if not self._should_continue_retrying():
            self._log_failure(error_type or type(error).__name__, error)
            return False

        prefix = self._format_prefix()
        self.logger.warning(
            f"{prefix}{template.format(self.attempt)} for {self.class_name}.{self.func_name} "
            f"in {self.delay:.2f} seconds. Type: {type(error).__name__}, Error: {error}")

        await asyncio.sleep(_add_jitter(self.delay))
        self.delay = min(self.delay * self.backoff_factor, self.max_delay)
        return True

    @staticmethod
    def _classify_retryable_error(e: Exception) -> str:
        msg = str(e).lower()
        if isinstance(e, (ccxt.RateLimitExceeded, ccxt.DDoSProtection)) or any(p in msg for p in _RATE_LIMIT_PHRASES):
            return "Rate limit/DDoS. Retry {}"
        if isinstance(e, (ccxt.RequestTimeout, TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) or "timeout" in msg:
            return "Timeout. Retry {}"
        if isinstance(e, (
            ccxt.NetworkError, aiohttp.ClientConnectorError, aiohttp.ClientOSError,
            socket.gaierror, ConnectionResetError,
        )):
            return "Network issue. Retry {}"
        if isinstance(e, OSError) and "network is unreachable" in msg:
            return "Network unreachable. Retry {}"
        return "Retry {}"

    @staticmethod
    def _is_exchange_rate_limit_error(e: ccxt.ExchangeError) -> bool:
        msg = str(e).lower()
        return any(p in msg for p in _RATE_LIMIT_PHRASES)

    async def handle_network_error(self, error: Exception) -> bool:

        template = self._classify_retryable_error(error)
        return await self._handle_retryable_error(template, error)

    async def handle_exchange_error(self, error: ccxt.ExchangeError) -> bool:

        if not self._is_exchange_rate_limit_error(error):
            prefix = self._format_prefix()
            self.logger.error(
                f"{prefix}Non-retryable ExchangeError in {self.class_name}.{self.func_name}: "
                f"{type(error).__name__} - {error}")
            return False

        template = "Rate limit (ExchangeError). Retry {}"
        return await self._handle_retryable_error(template, error, "ExchangeError")

    def handle_unexpected_error(self, error: Exception):

        prefix = self._format_prefix()
        self.logger.error(
            f"{prefix}Unexpected error in {self.class_name}.{self.func_name}: "
            f"{type(error).__name__} - {error}\n{traceback.format_exc()}")


class _ApiRetryContext:
    def __init__(self, instance, func, args, kwargs, max_retries, initial_delay, backoff_factor, max_delay,
                 retry_on_empty: bool = False):
        self.logger = instance.logger
        self.model = kwargs.get("model", args[0] if args else "unknown")
        self.func = func
        self.instance = instance
        self.args = args
        self.kwargs = kwargs
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay
        self.retry_on_empty = retry_on_empty or getattr(instance, "retry_on_empty", False)
        self.deadline = self._deadline(getattr(instance, "retry_timeframe", None))
        self.retry_reason = ""
        self.last_rejection_reason = ""
        self.transient = False

    @staticmethod
    def _deadline(timeframe: str | None) -> float | None:

        if not timeframe:
            return None
        now_ms = int(time.time() * 1000)
        next_candle_s = TimeframeValidator.calculate_next_candle_time(now_ms, timeframe) / 1000
        margin = min(_DEADLINE_MARGIN_SECONDS, TimeframeValidator.to_minutes(timeframe) * 15.0)
        return next_candle_s - margin

    async def execute_with_retry(self) -> dict[str, Any] | None:

        attempt = 0
        last_response: dict[str, Any] | None = None

        while attempt <= self.max_retries:
            try:
                response = await self.func(self.instance, *self.args, **self.kwargs)
                last_response = response

                if self._is_retryable_response(response):
                    if not self._should_retry(attempt):
                        break
                    record_rejected = getattr(self.instance, "_record_rejected_usage", None)
                    if record_rejected is not None:
                        await record_rejected(response, self.model)
                    await self._wait_and_increment(attempt)
                    attempt += 1
                    continue

                self._log_recovery(attempt)
                return response

            except Exception as e:
                self._log_exception(e)
                raise

        return last_response

    def _is_retryable_response(self, response: Any) -> bool:

        self.retry_reason = ""
        self.transient = False
        if response is None:
            return False
        if isinstance(response, dict):
            self.transient = self._check_dict_response(response)
        else:
            self.transient = self._check_sdk_response(response)
        retryable = self.transient or self._check_decisionless_reply(response)
        if retryable:
            self.last_rejection_reason = self.retry_reason
        return retryable

    def _check_decisionless_reply(self, response: Any) -> bool:

        if not self.retry_on_empty:
            return False
        error = response.get("error") if isinstance(response, dict) else getattr(response, "error", None)
        if error:
            return False
        content = self._extract_content(response)
        if content is None:
            return False
        reason = self._rejection_reason(response, content)
        if reason is None:
            return False
        self.retry_reason = f"reply without a usable JSON payload — {reason}"
        self.logger.warning(
            "Provider reply rejected for model %s — %s (completion_tokens=%s)",
            self.model, reason, self._completion_tokens(response),
        )
        self.logger.warning(
            "Rejected reply content for model %s (%s chars): %s", self.model, len(content), content
        )
        return True

    def _rejection_reason(self, response: Any, content: str) -> str | None:

        if self._first_choice(response) is None:
            return "reply carried no choices"
        if not content.strip():
            return "empty reply"
        finish_reason = self._finish_reason(response)
        if finish_reason in _INTERRUPTED_FINISH_REASONS:
            return f"reply interrupted by the provider (finish_reason={finish_reason})"
        payload, parse_error = self._first_json_object(content)
        if payload is None:
            if finish_reason in _TRUNCATED_FINISH_REASONS:
                return f"truncated at the output cap (finish_reason={finish_reason})"
            if finish_reason in _FILTERED_FINISH_REASONS:
                return f"reply stopped by the content filter (finish_reason={finish_reason})"
            if parse_error is None:
                suffix = f" (finish_reason={finish_reason})" if finish_reason else ""
                return f"prose without a JSON object{suffix}"
            return f"malformed JSON ({parse_error}, finish_reason={finish_reason or 'none'})"
        if not self._carries_no_payload(payload):
            return None
        return f"object without a payload key (finish_reason={finish_reason or 'none'})"

    @staticmethod
    def _should_retry_api_error(error_value: Any) -> bool:

        if isinstance(error_value, str):
            if error_value.startswith(_TRANSIENT_ERROR_PREFIXES):
                return True
            try:
                error_value = json.loads(error_value)
            except ValueError:
                return error_value == "timeout"
        if isinstance(error_value, dict):
            if error_value.get("code") in (500, 502, 503, 504):
                return True
            metadata = error_value.get("metadata")
            raw = metadata.get("raw") if isinstance(metadata, dict) else None
            if isinstance(raw, dict) and raw.get("retryable"):
                return True
        return error_value == "timeout"

    @staticmethod
    def _first_choice(response: Any) -> Any:

        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        return choices[0] if choices else None

    @staticmethod
    def _finish_reason(response: Any) -> str | None:

        first = _ApiRetryContext._first_choice(response)
        if first is None:
            return None
        reason = first.get("finish_reason") if isinstance(first, dict) else getattr(first, "finish_reason", None)
        return reason.strip().lower() if isinstance(reason, str) and reason.strip() else None

    @staticmethod
    def _carries_no_payload(payload: dict[str, Any]) -> bool:

        return set(payload) <= _META_PAYLOAD_KEYS

    @staticmethod
    def _error_label(error_value: Any) -> str:

        if isinstance(error_value, str):
            try:
                error_value = json.loads(error_value)
            except ValueError:
                pass
        if isinstance(error_value, str):
            if error_value == "timeout":
                return "(timeout)"
            for prefix in _TRANSIENT_ERROR_PREFIXES:
                if error_value.startswith(prefix):
                    return f"({prefix[:-1]})"
            return "(unspecified)"
        if isinstance(error_value, dict):
            code = error_value.get("code")
            if code is not None:
                return f"({code})"
            message = error_value.get("message")
            if isinstance(message, str):
                for prefix in _TRANSIENT_ERROR_PREFIXES:
                    if message.startswith(prefix):
                        return f"({prefix[:-1]})"
            return "(unspecified)"
        return "(unspecified)"

    @staticmethod
    def _completion_tokens(response: Any) -> Any:

        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        tokens = getattr(usage, "completion_tokens", None)
        if tokens is None and isinstance(usage, dict):
            tokens = usage.get("completion_tokens")
        return tokens if isinstance(tokens, int) else "?"

    @staticmethod
    def _first_json_object(content: str) -> tuple[dict[str, Any] | None, str | None]:

        first_brace = content.find("{")
        if first_brace == -1:
            return None, None
        try:
            payload, _ = json.JSONDecoder().raw_decode(content, first_brace)
        except ValueError as error:
            return None, str(error)
        return (payload, None) if isinstance(payload, dict) else (None, None)

    @classmethod
    def _extract_content(cls, response: Any) -> str | None:

        first = cls._first_choice(response)
        if first is None:
            return ""
        error = first.get("error") if isinstance(first, dict) else getattr(first, "error", None)
        if error:
            return None
        message = getattr(first, "message", None)
        if message is None and isinstance(first, dict):
            message = first.get("message")
        if message is None:
            return None
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        return content if isinstance(content, str) else None

    def _check_dict_response(self, response: dict[str, Any]) -> bool:

        if response.get("error") and self._should_retry_api_error(response["error"]):
            self.retry_reason = f"provider error {self._error_label(response['error'])}"
            self.logger.warning("Retryable top-level error for model %s: %s", self.model, response["error"])
            return True
        choices = response.get("choices", [])
        if choices:
            first_choice = choices[0]
            if "error" in first_choice:
                choice_error = first_choice["error"]
                if self._should_retry_api_error(choice_error):
                    if isinstance(choice_error, dict):
                        error_code = choice_error.get("code", "unknown")
                        error_msg = choice_error.get("message", "unknown")
                        metadata = choice_error.get("metadata")
                        provider = (
                            metadata.get("provider_name", "unknown")
                            if isinstance(metadata, dict) else "unknown"
                        )
                    else:
                        error_code = "unknown"
                        error_msg = str(choice_error)
                        provider = "unknown"
                    self.retry_reason = f"provider error {self._error_label(choice_error)}"
                    self.logger.warning("Retryable error from %s in response choices for model %s: [%s] %s", provider, self.model, error_code, error_msg)
                    return True
        return False

    @staticmethod
    def _sdk_error_dict(error: Any) -> dict[str, Any] | None:

        if not error:
            return None
        if isinstance(error, dict):
            return error
        try:
            return error.model_dump()
        except AttributeError:
            return {"message": str(error)}

    def _check_sdk_response(self, response: Any) -> bool:

        error = getattr(response, "error", None)
        error_dict = self._sdk_error_dict(error)
        if self._should_retry_api_error(error) or (error_dict and self._should_retry_api_error(error_dict)):
            self.retry_reason = f"provider error {self._error_label(error_dict or error)}"
            self.logger.warning("Retryable SDK error for model %s: %s", self.model, error)
            return True

        choices = getattr(response, "choices", None) or []
        choice_error = getattr(choices[0], "error", None) if choices else None
        error_dict = self._sdk_error_dict(choice_error)
        if not (error_dict and self._should_retry_api_error(error_dict)):
            return False

        self.retry_reason = f"provider error {self._error_label(error_dict)}"
        metadata = getattr(choice_error, "metadata", None)
        self.logger.warning(
            "Retryable SDK error from %s in choices for model %s: [%s] %s",
            getattr(metadata, "provider_name", "unknown"),
            self.model,
            getattr(choice_error, "code", "unknown"),
            getattr(choice_error, "message", "unknown"),
        )
        return True

    def _should_retry(self, attempt: int) -> bool:

        reason = f" (last reason: {self.retry_reason})" if self.retry_reason else ""
        if attempt >= self.max_retries:
            self.logger.error(
                "API call to model %s failed after %s retries%s", self.model, self.max_retries, reason
            )
            return False
        if self.deadline is not None and time.time() >= self.deadline:
            self.logger.error(
                "API call to model %s stopped after %s retries: the next analysis is due%s",
                self.model, attempt, reason,
            )
            return False
        return True

    def _wait_seconds(self, attempt: int) -> float:

        if self.deadline is None or not self.transient:
            return _add_jitter(min(self.initial_delay * (self.backoff_factor ** attempt), self.max_delay))
        remaining = max(0.0, self.deadline - time.time())
        if attempt >= self.max_retries - 1:
            return remaining
        return min(_add_jitter(_OFFLINE_INITIAL_DELAY * (_OFFLINE_BACKOFF_FACTOR ** attempt)), remaining)

    def _log_recovery(self, attempt: int) -> None:

        if attempt == 0:
            return
        retries = "retry" if attempt == 1 else "retries"
        self.logger.info(
            "Reply from model %s accepted on attempt %s of %s after %s %s (last reason: %s)",
            self.model, attempt + 1, self.max_retries + 1, attempt, retries,
            self.last_rejection_reason or "unknown",
        )

    async def _wait_and_increment(self, attempt: int) -> None:

        wait_time = self._wait_seconds(attempt)
        reason = f" — {self.retry_reason}" if self.retry_reason else ""
        self.logger.warning(
            "Retrying model %s in %.2fs (retry %s of %s)%s",
            self.model, wait_time, attempt + 1, self.max_retries, reason,
        )
        await asyncio.sleep(wait_time)

    def _log_exception(self, e: Exception):

        self.logger.error("Error in API call to model %s: %s - %s", self.model, type(e).__name__, e)
        self.logger.error("Traceback:\n%s", traceback.format_exc())


def retry_async(max_retries: int = -1, initial_delay: float = 1, backoff_factor: float = 2, max_delay: float = 3600):

    def decorator(func: Any):
        @functools.wraps(func)
        async def wrapper(self, *args: Any, **kwargs: Any):
            context = _RetryContext(self, func, args, kwargs, max_retries, initial_delay, backoff_factor, max_delay)

            while True:
                try:
                    return await func(self, *args, **kwargs)
                except _NETWORK_EXCEPTIONS as e:
                    if not await context.handle_network_error(e):
                        raise
                except ccxt.ExchangeError as e:
                    if not await context.handle_exchange_error(e):
                        raise
                except Exception as e:
                    context.handle_unexpected_error(e)
                    raise
        return wrapper
    return decorator


def retry_async_default(func: Any) -> Any:

    return retry_async(max_retries=3, initial_delay=1, backoff_factor=2, max_delay=30)(func)


def retry_api_call(
    max_retries: int = 3,
    initial_delay: float = 1,
    backoff_factor: float = 2,
    max_delay: float = 60,
    retry_on_empty: bool = False,
):

    def decorator(func: Any):
        @functools.wraps(func)
        async def wrapper(self, *args: Any, **kwargs: Any):
            context = _ApiRetryContext(
                self, func, args, kwargs, max_retries, initial_delay, backoff_factor, max_delay,
                retry_on_empty,
            )
            if getattr(self, "request_pacer", None) is None:
                return await context.execute_with_retry()
            with ApiCallTrace.scope():
                return await context.execute_with_retry()
        return wrapper
    return decorator


def retry_api_call_default(func: Any) -> Any:

    return retry_api_call(max_retries=5, initial_delay=1, backoff_factor=2, max_delay=30)(func)
