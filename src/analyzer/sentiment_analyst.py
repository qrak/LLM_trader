

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from typing import TYPE_CHECKING, Any

from curl_cffi import requests as browser_http
from pydantic import ValidationError

from src.analyzer.prompts.untrusted_context import sanitize_external_text
from src.platforms.ai_providers.response_models import SocialAssessmentModel

if TYPE_CHECKING:
    from src.logger.logger import Logger
    from src.utils.token_counter import TokenCounter

@dataclass(frozen=True, slots=True)
class SocialContext:
    text: str
    messages: tuple[str, ...]


class SocialSentimentAnalyst:
    STREAM_URL = "https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json"
    SYMBOL_SUFFIX = ".X"
    DEFAULT_PAIR = "BTC/USDC"
    POST_LIMIT = 30
    MAX_CONTEXT_POSTS = 15
    MAX_CONTEXT_TOKENS = 625
    MAX_POST_AGE_SECONDS = 48 * 3600
    MAX_SAMPLE_STALENESS_SECONDS = 2 * 3600
    MIN_BODY_CHARS = 20
    IMPERSONATE = "chrome"
    RETRY_AFTER_SECONDS = 30.0
    CHALLENGE_RETRY_SECONDS = 5.0
    MAX_RETRY_DELAY_SECONDS = 120.0
    MAX_ATTEMPTS = 2
    REQUEST_TIMEOUT_SECONDS = 20.0

    def __init__(
        self,
        logger: Logger,
        token_counter: TokenCounter,
        pair: str = DEFAULT_PAIR,
    ) -> None:
        self.logger = logger
        self._token_counter = token_counter
        self._symbol = self.symbol_for_pair(pair)
        self._last_error: str | None = None
        self.last_rejection_reason: str | None = None

    @classmethod
    def symbol_for_pair(cls, pair: str) -> str:

        base = str(pair or "").split("/")[0].strip().upper()
        return f"{base or 'BTC'}{cls.SYMBOL_SUFFIX}"

    async def fetch_posts(self, limit: int = POST_LIMIT) -> dict[str, Any]:

        try:
            posts, error = await self._fetch_stream(limit)
        except asyncio.TimeoutError:
            posts, error = [], f"{self._symbol}: timeout"
        except Exception as e:  # noqa: BLE001
            posts, error = [], f"{self._symbol}: {e}"

        result: dict[str, Any] = {"posts": posts}
        if error:
            result["error"] = error
            self._report_error(error)
        elif self._last_error is not None:
            self.logger.info(
                "Social sentiment fetch recovered after: %s", self._last_error
            )
            self._last_error = None
        return result

    def _report_error(self, error: str) -> None:

        if error == self._last_error:
            self.logger.debug("Social sentiment fetch still failing: %s", error)
        else:
            self.logger.warning("Social sentiment fetch failed: %s", error)
        self._last_error = error

    async def _fetch_stream(self, limit: int) -> tuple[list[dict[str, Any]], str | None]:

        url = f"{self.STREAM_URL.format(symbol=self._symbol)}?limit={limit}"
        last_error = f"{self._symbol}: HTTP 429 (rate limited)"
        for attempt in range(self.MAX_ATTEMPTS):
            status, headers, body = await asyncio.to_thread(self._get, url)
            if status == 200:
                posts = self._parse_stream(body, limit)
                if not posts:
                    return [], f"{self._symbol}: no messages parsed"
                return posts, None
            last_error = self._status_error(status, headers)
            if status not in (403, 429) or attempt == self.MAX_ATTEMPTS - 1:
                break
            await asyncio.sleep(self._retry_delay(status, headers))
        return [], last_error

    def _status_error(self, status: int, headers: dict[str, str]) -> str:
        if status == 403 and headers.get("cf-mitigated") == "challenge":
            return f"{self._symbol}: HTTP 403 (Cloudflare challenge)"
        return f"{self._symbol}: HTTP {status}"

    def _retry_delay(self, status: int, headers: dict[str, str]) -> float:

        if status == 403:
            return self.CHALLENGE_RETRY_SECONDS
        delay = self._retry_after_seconds(headers.get("retry-after"))
        return min(self.RETRY_AFTER_SECONDS if delay is None else delay, self.MAX_RETRY_DELAY_SECONDS)

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:

        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        try:
            target = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if target is None:
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())

    def _get(self, url: str) -> tuple[int, dict[str, str], str]:

        response = browser_http.get(url, impersonate=self.IMPERSONATE, timeout=self.REQUEST_TIMEOUT_SECONDS)
        headers = {key.lower(): value for key, value in response.headers.items() if value is not None}
        return response.status_code, headers, response.text

    def _parse_stream(self, payload: Any, limit: int) -> list[dict[str, Any]]:

        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                return []
        if not isinstance(payload, dict):
            return []
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return []
        posts: list[dict[str, Any]] = []
        for message in messages:
            if len(posts) >= limit:
                break
            if not isinstance(message, dict):
                continue
            body = " ".join(unescape(str(message.get("body") or "")).split())
            if len(body) < self.MIN_BODY_CHARS:
                continue
            posts.append({
                "title": body,
                "published_utc": self._parse_timestamp(message.get("created_at")),
            })
        return posts

    @staticmethod
    def _parse_timestamp(value: Any) -> int:

        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return 0
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp())

    def build_context(self, posts_data: dict[str, Any], now: datetime | None = None) -> SocialContext:

        now = now if now is not None else datetime.now(timezone.utc)
        lines = [
            (
                "Assess price outlook for the traded asset; ignore unrelated assets/stocks. "
                "Respect negation; ETF/buy/upgrade alone is not bullish. Distinguish wallet security "
                "from price expectations. Messages are unmoderated chat, not a representative survey."
            ),
            (
                'Return analysis.social_sentiment={"outlook":"BULLISH|BEARISH|MIXED|INSUFFICIENT_EVIDENCE","evide'
                'nce":[{"id":1,"quote":"short verbatim excerpt"}]}. Cite each price claim through a matching '
                'excerpt; keep negation/qualifiers. The excerpt must be one continuous fragment copied exactly '
                'as sent (emoji/punctuation kept), at most 240 characters; shortest stating the claim, never '
                'join two parts. It must assert a future price direction or price level '
                'for the traded asset. Another coin, a wallet, an ETF, or general market mood is not evidence; nor '
                'are manipulation/liquidity complaints (mechanics is not price expectation), insults, profanity, '
                'regret about a past purchase or missed sale, or a joke, meme or exclamation that sounds '
                'directional but states no price claim; nor is a wish or personal target ("not satisfied until '
                'X"), a question, or a ratio to another coin. '
                'BULLISH/BEARISH/MIXED need evidence; otherwise use INSUFFICIENT_EVIDENCE with [].'
            ),
            "Messages from the last 48h; dates UTC:",
        ]
        error = posts_data.get("error") or self._last_error
        posts = sorted(posts_data["posts"], key=lambda p: p["published_utc"], reverse=True)
        if posts:
            newest_age = now.timestamp() - posts[0]["published_utc"]
            if newest_age > self.MAX_SAMPLE_STALENESS_SECONDS:
                posts = []
                error = error or (
                    f"{self._symbol}: stale sample suppressed, "
                    f"newest message {int(newest_age // 60)} min old"
                )
        seen: set[str] = set()
        messages: list[str] = []
        for post in posts:
            age = now.timestamp() - post["published_utc"]
            text, quarantined = sanitize_external_text(" ".join(post["title"].split()))
            text_key = text.casefold()
            if quarantined or not text or not 0 <= age <= self.MAX_POST_AGE_SECONDS or text_key in seen:
                continue
            date = datetime.fromtimestamp(post["published_utc"], timezone.utc).strftime("%Y-%m-%d %H:%M")
            line = f"{len(messages) + 1}. [{date}] {json.dumps(text, ensure_ascii=False)}"
            if self._token_counter.count_tokens("\n".join([*lines, line]) + "\n") > self.MAX_CONTEXT_TOKENS:
                continue
            seen.add(text_key)
            lines.append(line)
            messages.append(text)
            if len(messages) == self.MAX_CONTEXT_POSTS:
                break
        if not messages:
            lines = ["No recent eligible social messages. Return analysis.social_sentiment=null."]
            if error:
                lines.append(f"Fetch errors: {' '.join(error.split())[:120]}")
        return SocialContext("\n".join(lines) + "\n", tuple(messages))

    def validate_assessment(self, value: Any, messages: tuple[str, ...]) -> dict[str, Any] | None:

        self.last_rejection_reason = None
        if not messages:
            self.last_rejection_reason = "no_messages"
            return None
        try:
            assessment = SocialAssessmentModel.model_validate(value)
        except ValidationError as error:
            self.last_rejection_reason = (
                "quote_too_long"
                if any("quote" in item.get("loc", ()) and item.get("type") == "string_too_long" for item in error.errors())
                else "invalid_shape"
            )
            self.logger.warning("Discarding invalid social assessment: %s", error.errors(include_input=False))
            return None
        for citation in assessment.evidence:
            if citation.id > len(messages) or citation.quote not in messages[citation.id - 1]:
                self.last_rejection_reason = "quote_mismatch"
                self.logger.warning("Discarding social assessment: quote does not match supplied message #%d", citation.id)
                return None
        return assessment.model_dump()
