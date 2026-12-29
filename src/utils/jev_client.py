from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx


class JevError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class JevResponse:
    answers: dict[str, Any]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: int = 0

    @staticmethod
    def _finite(value: Any) -> float | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    def _answer(self, name: str) -> dict[str, Any]:
        answer = self.answers.get(name)
        return answer if isinstance(answer, dict) else {}

    def noul(self, name: str) -> float | None:
        return self._finite(self._answer(name).get("noul"))

    def choice(self, name: str) -> str | None:
        value = self._answer(name).get("choice")
        if not isinstance(value, str):
            return None
        return value.strip().lower() or None

    def choice_confidence(self, name: str) -> float | None:
        return self._finite(self._answer(name).get("confidence"))

    def choice_probabilities(self, name: str) -> dict[str, float]:
        raw = self._answer(name).get("probabilities")
        if not isinstance(raw, dict):
            return {}
        result: dict[str, float] = {}
        for key, value in raw.items():
            number = self._finite(value)
            if number is not None:
                result[str(key)] = number
        return result

    def score(self, name: str) -> float | None:
        return self._finite(self._answer(name).get("score"))

    def score_confidence(self, name: str) -> float | None:
        return self._finite(self._answer(name).get("confidence"))


class JevClient:
    def __init__(
        self,
        *,
        url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 20.0,
        input_cost_per_million: float = 0.04,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_million = input_cost_per_million
        self._transport = transport

    async def ask(self, state: Any, questions: dict[str, Any]) -> JevResponse:
        started = time.perf_counter()
        payload = {"model": self.model, "state": state, "questions": questions}
        try:
            async with asyncio.timeout(self.timeout_seconds), httpx.AsyncClient(
                timeout=self.timeout_seconds, transport=self._transport
            ) as client:
                response = await client.post(
                    self.url,
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise JevError("jev request timeout") from exc
        except httpx.HTTPError as exc:
            raise JevError(f"jev request failed: {exc}") from exc
        if response.status_code != httpx.codes.OK:
            raise JevError(
                f"jev endpoint answered {response.status_code}: {response.text[:200]}",
                status_code=response.status_code,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise JevError("jev endpoint returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise JevError("jev endpoint returned no object body")
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise JevError("jev endpoint returned no answers")
        for name, question in questions.items():
            answer = answers.get(name)
            if not isinstance(answer, dict):
                raise JevError(f"jev endpoint returned no answer for {name!r}")
            kind = question.get("type") if isinstance(question, dict) else None
            if kind == "noul" and JevResponse._finite(answer.get("noul")) is None:
                raise JevError(f"jev answer {name!r} has no valid noul value")
            if kind == "choice":
                choice = answer.get("choice")
                if not isinstance(choice, str) or not choice.strip():
                    raise JevError(f"jev answer {name!r} has no valid choice")
                criteria = question.get("criteria") if isinstance(question, dict) else None
                if isinstance(criteria, dict):
                    allowed = {str(key).lower() for key in criteria}
                elif isinstance(criteria, (list, tuple, set)):
                    allowed = {str(item).lower() for item in criteria}
                else:
                    allowed = None
                if allowed is not None and choice.strip().lower() not in allowed:
                    raise JevError(f"jev answer {name!r} is not one of the allowed choices")
            if kind == "score" and JevResponse._finite(answer.get("score")) is None:
                raise JevError(f"jev answer {name!r} has no valid score")

        usage = body.get("usage")
        input_tokens = 0
        output_tokens = 0
        cost_usd: float | None = None
        if isinstance(usage, dict):
            input_tokens = int(JevResponse._finite(usage.get("input_tokens")) or 0)
            output_tokens = int(JevResponse._finite(usage.get("output_tokens")) or 0)
            reported_cost = JevResponse._finite(usage.get("cost"))
            cost_usd = (
                reported_cost
                if reported_cost is not None
                else input_tokens * self.input_cost_per_million / 1_000_000
            )
        model = body.get("model")
        return JevResponse(
            answers=answers,
            model=model if isinstance(model, str) and model else self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
