"""Transcript to CallAnalysis, with a local (Ollama) or hosted (OpenAI) model."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from pydantic import ValidationError

from .config import Settings
from .models import ANALYSIS_JSON_SCHEMA, CallAnalysis
from .scoring import SCORE_JSON_SCHEMA, average_score

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You analyze recorded sales calls for a sales team's CRM.
The transcript comes from speech recognition: there are no speaker labels and
some words may be misheard. Work out who the rep and the customer are from context.

Return JSON with:
- summary: 2-4 sentences a sales manager can read in ten seconds: who was called,
  what was offered, and how the call ended.
- sentiment: the customer's overall attitude: positive, neutral or negative.
- customer_interest: 0-100, how interested the customer sounded.
- objections: each objection or concern the customer raised, one short sentence
  each. Empty list if none.
- next_steps: concrete follow-ups agreed on or that the rep should take. Empty
  list if none.
- close_likelihood: 0-100, how likely this deal is to close based only on this
  call. 0 means the customer refused, 100 means they signed or committed on the call.

Use only what the transcript says. Do not invent names, prices or commitments."""

REP_PROMPT = """This is a sales call between two people, Speaker 1 and Speaker 2.
One is the sales rep, who offers the product, answers questions about it and
gives prices. The other is the customer, who has the need, asks and decides.
Which speaker is the sales rep?"""

_REP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sales_rep": {"type": "string", "enum": ["Speaker 1", "Speaker 2"]}},
    "required": ["sales_rep"],
    "additionalProperties": False,
}

# Rough characters per token for English speech; used to size Ollama's context.
_CHARS_PER_TOKEN = 4
# Room for the system prompt and the JSON answer.
_RESERVED_TOKENS = 2048


class AnalysisError(Exception):
    pass


class Analyzer(Protocol):
    @property
    def name(self) -> str: ...

    def analyze(self, transcript: str) -> CallAnalysis: ...

    def find_rep(self, transcript: str) -> int:
        """Which of `Speaker 1` and `Speaker 2` is the sales rep: 1 or 2."""
        ...


def _parse(raw: str) -> CallAnalysis:
    return CallAnalysis.model_validate_json(raw)


def _parse_rep(name: str, raw: str) -> int:
    try:
        return {"Speaker 1": 1, "Speaker 2": 2}[json.loads(raw)["sales_rep"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise AnalysisError(f"{name} didn't say who the rep is: {raw[:200]!r}") from exc


def _with_one_retry(name: str, ask: Any) -> CallAnalysis:
    """Ask the model; if its answer doesn't fit the schema, ask once more."""
    raw = ask()
    try:
        return _parse(raw)
    except ValidationError as first:
        log.warning("%s returned an invalid analysis, asking again: %s", name, first)
    raw = ask()
    try:
        return _parse(raw)
    except ValidationError as exc:
        raise AnalysisError(f"{name} returned an invalid analysis twice: {exc}") from exc


class OllamaAnalyzer:
    def __init__(self, host: str, model: str, max_ctx: int, client: Any = None) -> None:
        if client is None:
            import ollama

            client = ollama.Client(host=host, timeout=600)
        self._client = client
        self._model = model
        self._max_ctx = max_ctx

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    def context_size(self, transcript: str) -> int:
        """Smallest power-of-two window (at least 8192) that holds the call.

        Ollama silently drops the start of a prompt that doesn't fit its
        window, so a call too long for the largest allowed one is refused.
        """
        needed = len(transcript) // _CHARS_PER_TOKEN + len(SYSTEM_PROMPT) // 4 + _RESERVED_TOKENS
        if needed > self._max_ctx:
            raise AnalysisError(
                f"transcript needs about {needed} tokens, over SCA_OLLAMA_MAX_CTX={self._max_ctx}"
            )
        size = 8192
        while size < needed:
            size *= 2
        return min(size, self._max_ctx)

    def analyze(self, transcript: str) -> CallAnalysis:
        analysis = _with_one_retry(
            self.name, lambda: self._ask(SYSTEM_PROMPT, transcript, ANALYSIS_JSON_SCHEMA)
        )
        score = self._steady_score(transcript)
        if score is None:
            log.warning("%s gave no token probabilities; using its own score", self.name)
            return analysis
        return analysis.model_copy(update={"close_likelihood": score})

    def _steady_score(self, transcript: str) -> int | None:
        """Close likelihood averaged over the numbers the model was weighing.

        Its single best guess flips between, say, 70 and 85 on an unchanged
        call when the two are nearly tied; the average hardly moves. Asked on
        its own, so the score doesn't depend on how the summary was worded."""
        response = self._chat(
            SYSTEM_PROMPT, transcript, SCORE_JSON_SCHEMA, logprobs=True, top_logprobs=12
        )
        tokens = getattr(response, "logprobs", None) or []
        return average_score(
            [(t.token, {a.token: a.logprob for a in t.top_logprobs or ()}) for t in tokens]
        )

    def find_rep(self, transcript: str) -> int:
        return _parse_rep(self.name, self._ask(REP_PROMPT, transcript, _REP_SCHEMA))

    def _ask(self, system: str, transcript: str, schema: dict[str, Any]) -> str:
        return str(self._chat(system, transcript, schema)["message"]["content"])

    def _chat(self, system: str, transcript: str, schema: dict[str, Any], **extra: Any) -> Any:
        return self._client.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Transcript:\n{transcript}"},
            ],
            format=schema,
            options={"temperature": 0, "num_ctx": self.context_size(transcript)},
            **extra,
        )


class OpenAIAnalyzer:
    def __init__(self, api_key: str, model: str, client: Any = None) -> None:
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, timeout=300, max_retries=3)
        self._client = client
        self._model = model

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def analyze(self, transcript: str) -> CallAnalysis:
        return _with_one_retry(
            self.name,
            lambda: self._ask(SYSTEM_PROMPT, transcript, "call_analysis", ANALYSIS_JSON_SCHEMA),
        )

    def find_rep(self, transcript: str) -> int:
        return _parse_rep(self.name, self._ask(REP_PROMPT, transcript, "sales_rep", _REP_SCHEMA))

    def _ask(self, system: str, transcript: str, name: str, schema: dict[str, Any]) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Transcript:\n{transcript}"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
        )
        choice = response.choices[0]
        if choice.message.refusal:
            raise AnalysisError(f"{self.name} refused: {choice.message.refusal}")
        return str(choice.message.content or "")


def build_analyzer(settings: Settings) -> Analyzer:
    if settings.analyzer == "openai":
        if settings.openai_api_key is None:
            raise AnalysisError("SCA_ANALYZER=openai needs SCA_OPENAI_API_KEY (or OPENAI_API_KEY)")
        return OpenAIAnalyzer(settings.openai_api_key.get_secret_value(), settings.openai_model)
    return OllamaAnalyzer(settings.ollama_host, settings.ollama_model, settings.ollama_max_ctx)


def analysis_to_json(analysis: CallAnalysis) -> str:
    return json.dumps(analysis.model_dump(), ensure_ascii=False)
