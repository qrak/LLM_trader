
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MessageModel(BaseModel):
    role: str = "assistant"
    content: str = ""


class UsageModel(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    thoughts_token_count: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_reported: bool = False
    reported_cost: float | None = None


class ChoiceModel(BaseModel):
    message: MessageModel
    finish_reason: str | None = None
    error: dict[str, Any] | None = None


class ChatResponseModel(BaseModel):
    choices: list[ChoiceModel]
    usage: UsageModel | None = None
    id: str | None = None
    model: str | None = None
    error: str | None = None

    @classmethod
    def from_error(cls, error: str) -> "ChatResponseModel":

        return cls(choices=[], error=error)

    @classmethod
    def from_content(
        cls,
        content: str,
        role: str = "assistant",
        usage: UsageModel | None = None,
        model: str | None = None,
        response_id: str | None = None
    ) -> "ChatResponseModel":

        return cls(
            choices=[ChoiceModel(message=MessageModel(role=role, content=content))],
            usage=usage,
            model=model,
            id=response_id
        )


class TradingSignal(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE = "CLOSE"
    UPDATE = "UPDATE"


class TrendDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class TimeframeAlignment(str, Enum):
    ALIGNED = "ALIGNED"
    MIXED = "MIXED"
    DIVERGENT = "DIVERGENT"


class ConfluenceFactorsModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    trend_alignment: float | None = Field(default=None, ge=0, le=100)
    momentum_strength: float | None = Field(default=None, ge=0, le=100)
    volume_support: float | None = Field(default=None, ge=0, le=100)
    pattern_quality: float | None = Field(default=None, ge=0, le=100)
    support_resistance_strength: float | None = Field(default=None, ge=0, le=100)


class KeyLevelsModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    support: list[float] = Field(default_factory=list)
    resistance: list[float] = Field(default_factory=list)


class TrendModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    direction: TrendDirection | None = None
    strength_primary: int | None = Field(default=None, ge=0, le=100)
    strength_daily: int | None = Field(default=None, ge=0, le=100)
    timeframe_alignment: TimeframeAlignment | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_strength_4h(cls, data: Any) -> Any:

        if not isinstance(data, dict) or "strength_4h" not in data:
            return data
        migrated = dict(data)
        legacy = migrated.pop("strength_4h")
        if migrated.get("strength_primary") is None and legacy is not None:
            migrated["strength_primary"] = legacy
        return migrated


class SocialCitationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: int = Field(strict=True, ge=1)
    quote: str = Field(min_length=1, max_length=240)


class SocialAssessmentModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outlook: Literal["BULLISH", "BEARISH", "MIXED", "INSUFFICIENT_EVIDENCE"]
    evidence: list[SocialCitationModel]

    @model_validator(mode="after")
    def validate_evidence(self) -> "SocialAssessmentModel":

        citations = [(citation.id, citation.quote) for citation in self.evidence]
        if len(citations) != len(set(citations)):
            raise ValueError("Social evidence citations must be unique")
        if self.outlook != "INSUFFICIENT_EVIDENCE" and not self.evidence:
            raise ValueError("Social outlook requires message evidence")
        return self


class TradingAnalysisModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    signal: TradingSignal
    confidence: int = Field(ge=0, le=100)
    confluence_factors: ConfluenceFactorsModel | None = None
    entry_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)
    position_size: float | None = Field(default=None, ge=0, le=1)
    reasoning: str = ""
    key_levels: KeyLevelsModel | None = None
    trend: TrendModel | None = None
    structure: Literal["HIGHER_LOWS", "LOWER_HIGHS", "MIXED", "UNCLEAR"] | None = None
    social_sentiment: SocialAssessmentModel | None = None
    risk_reward_ratio: float | None = Field(default=None, ge=0)
    symbol: str | None = None
    order_type: str | None = None
    quantity: float | None = Field(default=None, ge=0)
    reduce_only: bool = False
    leverage: float = Field(default=1.0, ge=1.0)

    @model_validator(mode="after")
    def validate_signal_execution_fields(self) -> "TradingAnalysisModel":

        if self.signal in (TradingSignal.BUY, TradingSignal.SELL):
            required_fields = {
                "entry_price": self.entry_price,
                "stop_loss": self.stop_loss,
                "take_profit": self.take_profit,
                "risk_reward_ratio": self.risk_reward_ratio,
                "position_size": self.position_size,
            }
            missing_fields = [field_name for field_name, field_value in required_fields.items() if field_value is None]
            if missing_fields:
                raise ValueError(
                    f"{self.signal.value} response is missing required execution fields: {', '.join(missing_fields)}"
                )
        if self.signal == TradingSignal.UPDATE:
            if self.entry_price is None:
                raise ValueError("UPDATE response requires entry_price to represent the current price")
            if self.stop_loss is None and self.take_profit is None:
                raise ValueError("UPDATE response must include a new stop_loss or take_profit")
        return self


class TradingAnalysisResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: ClassVar[str] = "trading-analysis-response-v1"
    analysis: TradingAnalysisModel
