

from __future__ import annotations

import io
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from src.notifiers.notifier import (
    NOT_EXECUTED_PREFIX,
    DiscordNotifier,
    format_utc_stamp,
)
from src.parsing.unified_parser import UnifiedParser
from tests.conftest import make_config, make_position


class DummyBot:
    def __init__(self) -> None:
        self.user = SimpleNamespace(name="DummyBot")

    def event(self, fn: Any) -> Any:
        return fn

    def get_channel(self, _channel_id: int) -> Any:
        return MagicMock()


def notifier() -> DiscordNotifier:

    unified_parser = MagicMock()
    unified_parser.extract_text_before_json.return_value = "Reasoning text"
    formatter = MagicMock()
    formatter.fmt.side_effect = lambda value: str(value)
    file_handler = MagicMock()
    file_handler.track_message = AsyncMock(return_value=True)
    return DiscordNotifier(
        logger=MagicMock(),
        config=make_config(QUOTE_CURRENCY="USDC", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h"),
        unified_parser=unified_parser,
        formatter=formatter,
        bot=DummyBot(),
        file_handler=file_handler,
    )


def sent_embed(subject: DiscordNotifier) -> discord.Embed:

    return subject._send_embed.await_args.args[0]


def field_value(embed: discord.Embed, name: str) -> str | None:
    for field in embed.fields:
        if field.name == name:
            return field.value
    return None


class TestAnalysisNarrative:
    async def test_json_only_reply_sends_a_card_without_internal_reasoning(self) -> None:
        subject = notifier()
        subject.unified_parser = UnifiedParser(logger=subject.logger)
        subject.send_message = AsyncMock()
        subject._send_embed = AsyncMock()
        analysis = {"signal": "HOLD", "confidence": 72, "reasoning": "Internal journal and EV calculation." * 200}

        for raw_response in (
            '{"ev_scenarios": [], "analysis": {"signal": "HOLD", "reasoning": "' + analysis["reasoning"] + '"}}',
            '```json\n{"analysis": {"signal": "HOLD"}}\n```',
            '```\n{"analysis": {"signal": "HOLD"}}\n```',
            "",
        ):
            subject._send_embed.reset_mock()
            await subject.send_analysis_notification(
                result={"analysis": analysis, "raw_response": raw_response},
                symbol="BTC/USDC",
                timeframe="4h",
                channel_id=123,
            )

            subject.send_message.assert_not_awaited()
            subject._send_embed.assert_awaited_once()
            embed = sent_embed(subject)
            assert embed.title == "📊 BTC/USDC 4h @ binance - HOLD"
            assert "BTC/USDC" in embed.title
            assert "4h" in embed.title
            assert embed.description == "The model did not provide a readable summary."
            assert field_value(embed, "Model score") == "72/100"

    async def test_human_narrative_is_sent_without_the_json(self) -> None:
        subject = notifier()
        subject.unified_parser = UnifiedParser(logger=subject.logger)
        subject.send_message = AsyncMock()
        subject._send_embed = AsyncMock()

        for payload in ('```json\n{"analysis":{"signal":"HOLD"}}\n```', '{"analysis":{"signal":"HOLD"}}'):
            await subject.send_analysis_notification(
                result={
                    "analysis": {"signal": "HOLD", "confidence": 72},
                    "raw_response": f"HOLD: price is mid-range.\n\n{payload}",
                },
                symbol="BTC/USDC",
                timeframe="4h",
                channel_id=123,
            )

            subject.send_message.assert_not_awaited()
            assert sent_embed(subject).description == "HOLD: price is mid-range."


class TestRecommendationNotExecuted:
    async def test_embed_marks_the_recommendation_without_a_second_message(self) -> None:
        subject = notifier()
        subject.send_message = AsyncMock()
        subject._send_embed = AsyncMock()

        await subject.send_analysis_notification(
            result={"analysis": {"signal": "UPDATE", "confidence": 70, "reasoning": "Move the stop."}, "raw_response": "text"},
            symbol="BTC/USDC",
            timeframe="4h",
            channel_id=123,
            execution_note="Recommendation UPDATE NOT executed: the position is closed.",
        )

        subject.send_message.assert_not_awaited()

        embed = sent_embed(subject)
        assert embed.title == f"{NOT_EXECUTED_PREFIX}: BTC/USDC 4h @ binance - UPDATE"
        assert NOT_EXECUTED_PREFIX in embed.description
        assert "the position is closed" in (field_value(embed, NOT_EXECUTED_PREFIX) or "")

    async def test_without_a_note_the_card_stays_a_plain_analysis(self) -> None:
        subject = notifier()
        subject.send_message = AsyncMock()
        subject._send_embed = AsyncMock()

        await subject.send_analysis_notification(
            result={"analysis": {"signal": "BUY", "confidence": 70, "reasoning": "Breakout."}, "raw_response": "text"},
            symbol="BTC/USDC",
            timeframe="4h",
            channel_id=123,
        )

        subject.send_message.assert_not_awaited()
        embed = sent_embed(subject)
        assert NOT_EXECUTED_PREFIX not in embed.title
        assert embed.description == "Reasoning text"

    def test_embed_builder_is_backwards_compatible(self) -> None:
        subject = notifier()
        plain = subject._create_analysis_embed({"signal": "UPDATE", "confidence": 70}, "BTC/USDC", "4h")
        noted = subject._create_analysis_embed(
            {"signal": "UPDATE", "confidence": 70}, "BTC/USDC", "4h", execution_note="not executed"
        )

        assert plain is not None and noted is not None
        assert plain.title == "📊 BTC/USDC 4h @ binance - UPDATE"
        assert noted.title == f"{NOT_EXECUTED_PREFIX}: BTC/USDC 4h @ binance - UPDATE"


class TestPositionStatusVerification:
    async def test_exchange_verified_card_uses_the_clean_open_title(self) -> None:
        subject = notifier()
        subject._send_embed = AsyncMock()
        checked_at = datetime(2026, 9, 22, 17, 32, tzinfo=timezone.utc)

        await subject.send_position_status(
            position=make_position(symbol="BTC/USDC"),
            current_price=86100.0,
            channel_id=123,
            verification="exchange_verified",
            verified_at=checked_at,
        )

        embed = sent_embed(subject)
        assert embed.title == "📈 Open LONG Position - BTC/USDC 4h @ binance"
        assert "BTC/USDC" in embed.title
        assert "4h" in embed.title
        description = embed.description or ""
        assert "position and its protection are active" in description
        state = field_value(embed, "Position State") or ""
        assert state == f"✅ Exchange-verified {format_utc_stamp(checked_at)} — protection active"
        assert "executor-reported" not in embed.title
        assert "NOT exchange-verified" not in description

    async def test_executor_reported_card_never_claims_exchange_verification(self) -> None:

        subject = notifier()
        subject._send_embed = AsyncMock()
        checked_at = datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)

        await subject.send_position_status(
            position=make_position(symbol="BTC/USDC"),
            current_price=81100.0,
            channel_id=123,
            verification="executor_reported",
            verified_at=checked_at,
        )

        embed = sent_embed(subject)
        assert "executor-reported" in embed.title
        assert "BTC/USDC 4h @ binance" in embed.title
        assert "NOT exchange-verified" in embed.description
        state = field_value(embed, "Position State") or ""
        assert "executor-reported" in state
        assert "NOT exchange-verified" in state
        assert format_utc_stamp(checked_at) in state
        assert "✅" not in state
        assert "Exchange State" not in [f.name for f in embed.fields]

    async def test_legacy_verified_value_is_downgraded_to_unverified(self) -> None:

        subject = notifier()
        subject._send_embed = AsyncMock()

        await subject.send_position_status(
            position=make_position(symbol="BTC/USDC"), current_price=81100.0, channel_id=123,
            verification="verified",
            verified_at=datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc),
        )

        embed = sent_embed(subject)
        assert "UNVERIFIED" in embed.title
        assert "BTC/USDC 4h @ binance" in embed.title
        state = field_value(embed, "Position State") or ""
        assert "UNVERIFIED" in state
        assert "✅" not in state
        assert "Exchange State" not in [f.name for f in embed.fields]

    async def test_unverified_card_is_an_explicit_warning(self) -> None:
        subject = notifier()
        subject._send_embed = AsyncMock()
        last_confirmed = datetime(2026, 9, 21, 11, 0, tzinfo=timezone.utc)

        await subject.send_position_status(
            position=make_position(symbol="BTC/USDC"),
            current_price=81100.0,
            channel_id=123,
            verification="unverified",
            verified_at=last_confirmed,
            verification_detail="executor position query failed",
        )

        embed = sent_embed(subject)
        assert "UNVERIFIED" in embed.title
        assert "BTC/USDC 4h @ binance" in embed.title
        assert "NOT proof of an open position" in embed.description
        assert "executor position query failed" in embed.description
        assert "UNVERIFIED" in (field_value(embed, "Position State") or "")
        assert format_utc_stamp(last_confirmed) in (field_value(embed, "Position State") or "")

    async def test_paper_card_never_claims_unverified_or_turns_orange(self) -> None:
        subject = notifier()
        subject._send_embed = AsyncMock()

        await subject.send_position_status(
            position=make_position(symbol="BTC/USDC"),
            current_price=81100.0,
            channel_id=123,
            verification="paper",
        )

        embed = sent_embed(subject)
        state = field_value(embed, "Position State") or ""
        assert "(paper)" in embed.title
        assert "BTC/USDC 4h @ binance" in embed.title
        assert "UNVERIFIED" not in embed.title
        assert "UNVERIFIED" not in (embed.description or "")
        assert "UNVERIFIED" not in state
        assert "nothing to verify" in (embed.description or "")
        assert "paper" in state
        assert embed.color != discord.Color.orange()

    async def test_call_without_verification_defaults_to_unverified(self) -> None:

        subject = notifier()
        subject._send_embed = AsyncMock()

        await subject.send_position_status(make_position(symbol="BTC/USDC"), 81100.0, 123)

        embed = sent_embed(subject)
        assert embed.title.startswith("⚠️ Position Status UNVERIFIED")
        assert "BTC/USDC 4h @ binance" in embed.title
        state = field_value(embed, "Position State") or ""
        assert "UNVERIFIED" in state
        assert "executor tracker only" in state

    def test_stamp_formatter_treats_naive_timestamps_as_utc(self) -> None:
        naive_stamp = datetime(2026, 9, 21, 9, 32, 51)  # noqa: DTZ001
        assert format_utc_stamp(naive_stamp) == "2026-09-21 09:32:51 UTC"
        assert format_utc_stamp(None) == "unknown"


class TestLongNarrative:
    async def test_overflowing_narrative_is_chunked_with_the_market_header_everywhere(self) -> None:
        subject = notifier()
        subject.unified_parser = MagicMock()
        subject.unified_parser.extract_text_before_json.return_value = "n" * 5000
        subject._send_embed = AsyncMock()
        subject._runtime.ready_event.set()
        channel = MagicMock()
        channel.send = AsyncMock(return_value=SimpleNamespace(id=5))
        subject.bot.get_channel = MagicMock(return_value=channel)
        header = "**BTC/USDC 4h @ binance - Analysis**"

        with patch("src.notifiers.notifier.asyncio.sleep", AsyncMock()):
            await subject.send_analysis_notification(
                result={"analysis": {"signal": "HOLD", "confidence": 72}, "raw_response": "huge"},
                symbol="BTC/USDC",
                timeframe="4h",
                channel_id=123,
            )

        chunks = [call.kwargs["content"] for call in channel.send.await_args_list]
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.startswith(header)
            assert len(chunk) <= 2000
        assert subject.file_handler.track_message.await_count == len(chunks)
        assert subject.file_handler.track_message.await_args_list[0].kwargs["expire_after"] == 604800
        assert sent_embed(subject).description == ""


class TestMarketLabelCards:
    async def test_performance_summary_title_names_the_market_and_keeps_the_symbol_footer(self) -> None:
        subject = notifier()
        subject._send_embed = AsyncMock()
        history = [
            {
                "action": "BUY",
                "price": 100.0,
                "quantity": 1.0,
                "fee": 0.0,
                "execution_quality": {"eligible": True, "paper": False},
            },
            {
                "action": "CLOSE_LONG",
                "price": 110.0,
                "quantity": 1.0,
                "fee": 0.0,
                "reasoning": "close",
                "execution_quality": {"eligible": True, "paper": False},
            },
        ]

        await subject.send_performance_stats(history, symbol="BTC/USDC", channel_id=123)

        embed = sent_embed(subject)
        assert embed.title == "📈 Trading Performance Summary - BTC/USDC 4h @ binance"
        assert "BTC/USDC" in embed.title
        assert "4h" in embed.title
        assert embed.footer.text == "Symbol: BTC/USDC"

    async def test_chart_caption_names_the_market_and_keeps_the_safe_filename(self) -> None:
        subject = notifier()
        channel = MagicMock()
        channel.send = AsyncMock(return_value=SimpleNamespace(id=9))
        subject.bot.get_channel = MagicMock(return_value=channel)

        await subject._send_analysis_chart(
            chart_image=io.BytesIO(b"fake_png_bytes"),
            symbol="BTC/USDC",
            timeframe="4h",
            channel_id=123,
        )

        caption = channel.send.await_args.kwargs["content"]
        assert caption == "📈 BTC/USDC 4h @ binance - chart snapshot"
        assert "BTC/USDC" in caption
        assert "4h" in caption
        assert channel.send.await_args.kwargs["file"].filename == "BTC_USDC_4h_analysis_chart.png"
