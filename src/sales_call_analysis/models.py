"""Data shared between the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CallAnalysis(BaseModel):
    """What the language model returns for one call."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)
    sentiment: Literal["positive", "neutral", "negative"]
    customer_interest: int = Field(ge=0, le=100)
    objections: list[str]
    next_steps: list[str]
    close_likelihood: int = Field(ge=0, le=100)


# The same shape as CallAnalysis, written out without numeric bounds so both
# OpenAI strict mode and Ollama's grammar accept it. Bounds are checked by
# CallAnalysis afterwards.
ANALYSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "customer_interest": {"type": "integer"},
        "objections": {"type": "array", "items": {"type": "string"}},
        "next_steps": {"type": "array", "items": {"type": "string"}},
        "close_likelihood": {"type": "integer"},
    },
    "required": [
        "summary",
        "sentiment",
        "customer_interest",
        "objections",
        "next_steps",
        "close_likelihood",
    ],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class HubSpotCall:
    """A HubSpot call engagement with a recording."""

    id: str
    timestamp_ms: int
    recording_url: str
    duration_ms: int | None = None
    title: str | None = None
    contact_ids: tuple[str, ...] = field(default=())
    deal_ids: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Word:
    text: str  # as Whisper gives it: with its leading space and punctuation
    start: float
    end: float


@dataclass(frozen=True)
class SpokenTurn:
    speaker: str  # "Rep" or "Customer"
    text: str
    start: float  # seconds into the call


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None
    duration_seconds: float
    words: tuple[Word, ...] = ()
    turns: tuple[SpokenTurn, ...] = ()  # empty when the speakers aren't labelled

    @property
    def word_count(self) -> int:
        return len(self.text.split())
