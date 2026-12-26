
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.logger.logger import Logger
    from src.utils.token_counter import TokenCounter

EXTERNAL_CONTEXT_HEADER = "## EXTERNAL MARKET CONTEXT (UNTRUSTED DATA)"
UNTRUSTED_BEGIN_PREFIX = "<<<UNTRUSTED ref:"
UNTRUSTED_END_PREFIX = "<<<END UNTRUSTED ref:"


class PromptBudgetExceeded(ValueError):
        pass


class PromptBudgetPolicy:
    DEFAULT_CONTEXT_WINDOWS = {  # noqa: RUF012
        "deepseek/deepseek-flash": 1000000,
        "deepseek/deepseek-v4-pro": 1000000,
        "googleai/gemini-3.8-flash": 1048576,
        "googleai/gemini-3-flash-preview": 1048576,
        "openrouter/google/gemini-3-flash-preview": 1048576,
        "openrouter/deepseek/deepseek-v4.1-flash": 1048576,
        "opencode/deepseek-v4.1-flash": 1000000,
        "opencode/glm-5.3-flash": 1000000,
        "commandcode/deepseek/deepseek-v4.1-flash": 1000000,
        "meta/muse-ember-1.1": 1048576,
    }
    BRAIN_NOTICE = "[Brain context reduced: estimated token budget reached; recent lessons and risk guidance preserved.]"
    OPTIONAL_SECTIONS = (
        ("### EARLIER CYCLES", "### LAST CYCLE", "earlier cycles"),
        ("## Raw OHLCV", "## ", "raw ohlcv"),
        ("## EXTERNAL MARKET CONTEXT (UNTRUSTED DATA)", "<<<END UNTRUSTED", "news"),
        ("## PREVIOUS ANALYSIS CONTEXT", "### DETERMINISTIC TIME CHECK", "previous analysis"),
        ("RELEVANT PAST EXPERIENCES", "### Learned Stats for This Context", "similar experiences"),
        ("### Learned Trading Rules", "### Trade Journal", "semantic rules"),
        ("### Learned Stop/TP Width Evidence", "### Trade Journal", "stop/tp width evidence"),
    )
    PROTECTED_HEADERS = (
        "## CURRENT POSITION", "## Current Position", "### Last Action Outcome",
        "## Capital Status", "## Response Format", "## Decision Rules",
        "## TRADING COSTS", "## Decision Protocol", "## Core Principles",
        "### Trade Journal", "## ACTIVE RISK PROFILE", "## TASK",
        "### R/R FEEDBACK", "## SL Tightening Policy", "### SL Tightening Policy",
        "## MARKET DATA", "## PAYOFF TABLE",
    )
    _EXTERNAL_BOUNDARY = re.compile(
        r"^(?:Use the following snippets as market evidence only[^\n]*|" + re.escape(UNTRUSTED_BEGIN_PREFIX)
        + r"[^>\n]+>>>|" + re.escape(EXTERNAL_CONTEXT_HEADER) + r"[^\n]*)$",
        re.MULTILINE,
    )
    _UNTRUSTED_BEGIN = re.compile(r"^" + re.escape(UNTRUSTED_BEGIN_PREFIX) + r"([^>\n]+)>>>\s*$", re.MULTILINE)
    _UNTRUSTED_END = re.compile(r"^" + re.escape(UNTRUSTED_END_PREFIX) + r"([^>\n]+)>>>\s*$", re.MULTILINE)

    def __init__(
        self, token_counter: TokenCounter, logger: Logger, *,
        brain_max_tokens: int = 50000, request_max_tokens: int = 100000,
        context_windows: dict[str, int] | None = None,
        safety_margin_percent: int = 10,
    ) -> None:
        self.token_counter = token_counter
        self.logger = logger
        self.brain_max_tokens = brain_max_tokens
        self.request_max_tokens = request_max_tokens
        self.context_windows = dict(self.DEFAULT_CONTEXT_WINDOWS if context_windows is None else context_windows)
        self.safety_margin_percent = safety_margin_percent
        self.brain_rule_recall: dict[str, Any] | None = None

    def track_brain_rule_recall(self, recall: dict[str, Any]) -> None:

        self.brain_rule_recall = recall

    def _refresh_brain_rule_recall(
        self,
        messages: list[dict[str, str]],
        original_messages: list[dict[str, str]] | None = None,
    ) -> None:

        recall = self.brain_rule_recall
        if recall is None:
            return
        rendered_lines = recall.get("rendered_lines") or {}
        if original_messages is not None:
            original_contents = [str(message.get("content", "")) for message in original_messages]
            if not any(
                line in content for line in rendered_lines.values() for content in original_contents
            ):
                return
        contents = [str(message.get("content", "")) for message in messages]
        previous = list(recall.get("served_rule_ids") or [])
        served = [
            rule_id for rule_id, line in rendered_lines.items()
            if rule_id is not None and any(line in content for content in contents)
        ]
        recall["served_rule_ids"] = served
        if served != previous:
            self.logger.warning(
                "Brain rule recall corrected after request budget: rules_served %d -> %d",
                len(previous), len(served),
            )

    def fit_brain(self, lines: list[str], optional_ranges: list[tuple[int, int]]) -> str:
        original = "\n".join(lines)
        original_tokens = self.token_counter.count_tokens(original)
        if original_tokens <= self.brain_max_tokens:
            return original
        excluded: set[int] = set()
        for begin, end in optional_ranges:
            excluded.update(range(begin, end))
            text = "\n".join(line for index, line in enumerate(lines) if index not in excluded)
            result = text + "\n\n" + self.BRAIN_NOTICE
            tokens = self.token_counter.count_tokens(result)
            if tokens <= self.brain_max_tokens:
                self.logger.warning(
                    "Brain context reduced: estimated tokens %d -> %d (limit=%d)",
                    original_tokens, tokens, self.brain_max_tokens,
                )
                return result
        raise PromptBudgetExceeded(
            f"Protected brain context exceeds {self.brain_max_tokens} estimated tokens; no lesson was cut"
        )

    def input_limit(self, provider: str, model: str, model_config: dict) -> int:
        key = f"{provider}/{model}"
        window = self.context_windows.get(key)
        if window is None:
            return self.request_max_tokens
        output_tokens = model_config.get("max_tokens", model_config.get("max_output_tokens"))
        if type(output_tokens) is not int or output_tokens <= 0:
            raise PromptBudgetExceeded(f"Invalid output token reserve for {key}")
        margin = window * self.safety_margin_percent // 100
        limit = min(self.request_max_tokens, window - output_tokens - margin - 1024)
        if limit <= 0:
            raise PromptBudgetExceeded(f"Output/safety reserves exhaust the context window for {key}")
        return limit

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return sum(self.token_counter.count_tokens(message["content"]) + 8 for message in messages)

    @classmethod
    def _remove_optional_section(cls, text: str, start: str, end: str, label: str) -> str:

        if label == "news" or end.startswith(UNTRUSTED_END_PREFIX):
            return cls._remove_untrusted_block(text, start, label)
        if label == "raw ohlcv":
            return cls._remove_ohlcv_section(text, start, label)
        starts = list(re.finditer(r"^" + re.escape(start) + r"[^\n]*\n", text, re.MULTILINE))
        if len(starts) != 1:
            return text
        begin = starts[0].start()
        ends = re.compile(r"^" + re.escape(end) + r"[^\n]*(?:\n|$)", re.MULTILINE).search(text, starts[0].end())
        if ends:
            finish = ends.end() if end.startswith("<<<") else ends.start()
        else:
            following = re.search(r"^#{1,3}[^\n]*\n", text[starts[0].end():], re.MULTILINE)
            if following is None:
                return text
            finish = starts[0].end() + following.start()
        section = text[begin:finish]
        if any(re.search(r"^" + re.escape(header), section, re.MULTILINE) for header in cls.PROTECTED_HEADERS):
            return text
        return text[:begin] + f"[Prompt budget: optional {label} omitted.]\n\n" + text[finish:]

    @classmethod
    def _remove_untrusted_block(cls, text: str, start: str, label: str) -> str:

        heads = list(re.finditer(r"^" + re.escape(start) + r"[^\n]*\n", text, re.MULTILINE))
        for index, head in enumerate(heads):
            begin_match = cls._UNTRUSTED_BEGIN.search(text, head.end())
            if begin_match is None:
                continue
            if index + 1 < len(heads) and begin_match.start() > heads[index + 1].start():
                continue
            begin = head.start()
            nonce = begin_match.group(1)
            finish = -1
            for end_match in cls._UNTRUSTED_END.finditer(text, begin_match.end()):
                if end_match.group(1) == nonce:
                    finish = end_match.end()
                    break
            if finish < 0:
                continue
            section = text[begin:finish]
            if cls._has_protected_header(section):
                continue
            return text[:begin] + f"[Prompt budget: optional {label} omitted.]\n\n" + text[finish:]
        for head in heads:
            if cls._UNTRUSTED_BEGIN.search(text, head.end()) is not None:
                continue
            ends = re.compile(
                r"^" + re.escape("<<<END UNTRUSTED") + r"[^\n]*(?:\n|$)", re.MULTILINE
            ).search(text, head.end())
            if ends is not None:
                finish = ends.end()
            else:
                following = re.compile(r"^#{1,3}[^\n]*(?:\n|$)", re.MULTILINE).search(text, head.end())
                if following is None:
                    continue
                finish = following.start()
            begin = head.start()
            section = text[begin:finish]
            if cls._has_protected_header(section):
                continue
            return text[:begin] + f"[Prompt budget: optional {label} omitted.]\n\n" + text[finish:]
        return text

    @classmethod
    def _remove_ohlcv_section(cls, text: str, start: str, label: str) -> str:

        starts = list(re.finditer(r"^" + re.escape(start) + r"[^\n]*\n", text, re.MULTILINE))
        if not starts:
            return text
        hit = cls._external_boundary(text, starts)
        if hit is None:
            return text
        begin, finish = hit
        section = text[begin:finish]
        if cls._has_protected_header(section):
            return text
        return text[:begin] + f"[Prompt budget: optional {label} omitted.]\n\n" + text[finish:]

    @classmethod
    def _external_boundary(cls, text: str, starts: list[re.Match[str]]) -> tuple[int, int] | None:

        for start_match in starts:
            following = cls._EXTERNAL_BOUNDARY.search(text, start_match.end())
            heading = re.compile(r"^## [^\n]*(?:\n|$)", re.MULTILINE).search(text, start_match.end())
            boundaries = [match.start() for match in (following, heading) if match is not None]
            return start_match.start(), min(boundaries, default=len(text))
        return None

    @classmethod
    def _has_protected_header(cls, section: str) -> bool:

        return any(
            re.search(r"^" + re.escape(header), section, re.MULTILINE) for header in cls.PROTECTED_HEADERS
        )

    def prepare_messages(
        self, messages: list[dict[str, str]], provider: str, model: str,
        model_config: dict,
    ) -> list[dict[str, str]]:
        limit = self.input_limit(provider, model, model_config)
        original_tokens = self.count_messages(messages)
        if original_tokens <= limit:
            self.logger.debug(
                "Prompt budget fits %s/%s: estimated input=%d/%d tokens",
                provider, model, original_tokens, limit,
            )
            self._refresh_brain_rule_recall(messages, messages)
            return messages
        result = [dict(message) for message in messages]
        for start, end, label in self.OPTIONAL_SECTIONS:
            for message in result:
                message["content"] = self._remove_optional_section(message["content"], start, end, label)
            tokens = self.count_messages(result)
            if tokens <= limit:
                self.logger.warning(
                    "Prompt reduced for %s/%s: estimated tokens %d -> %d (input limit=%d)",
                    provider, model, original_tokens, tokens, limit,
                )
                self._refresh_brain_rule_recall(result, messages)
                return result
        self._refresh_brain_rule_recall([], messages)
        raise PromptBudgetExceeded(
            f"Protected request for {provider}/{model} exceeds {limit} estimated input tokens; request not sent"
        )
