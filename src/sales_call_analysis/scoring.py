"""A close likelihood that stays put: the average of the numbers the language
model was weighing, instead of whichever one came out on top."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

SCORE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"close_likelihood": {"type": "integer"}},
    "required": ["close_likelihood"],
    "additionalProperties": False,
}
# Goes into the evaluation's prompt hash: change it when the method changes, so
# results from different methods are never mixed.
SCORE_METHOD = "average-1"

# One generated token: its text and the log-probability of each candidate.
Token = tuple[str, Mapping[str, float]]


def _digits(candidates: Mapping[str, float]) -> dict[str, float]:
    """Probabilities of the candidates that are numbers, scaled to sum to 1."""
    found: dict[str, float] = {}
    for text, logprob in candidates.items():
        number = text.strip()
        if number.isascii() and number.isdigit():
            found[number] = found.get(number, 0.0) + math.exp(logprob)
    total = sum(found.values())
    return {number: p / total for number, p in found.items()} if total > 0 else {}


def average_score(tokens: Sequence[Token]) -> int | None:
    """The probability-weighted average of the 0-100 answer in `tokens`, or
    None if they hold no usable number or no probabilities.

    Some models write a number as one token ("85"), others digit by digit
    ("8", "5"). In the second case the first digit's candidates stand for
    their tens (a "7" next to a chosen 85 counts as 70); the chosen digit also
    gets the average of its second digit.
    """
    texts = [text.strip() for text, _ in tokens]
    first = next((i for i, t in enumerate(texts) if t.isascii() and t.isdigit()), None)
    if first is None:
        return None
    written = ""
    for text in texts[first:]:
        if not (text.isascii() and text.isdigit()):
            break
        written += text
    chosen = int(written)
    candidates = _digits(tokens[first][1])
    if chosen > 100 or texts[first] not in candidates:
        return None

    whole_numbers = any(len(number) > 1 for number in candidates)

    def value(number: str) -> float:
        if whole_numbers:
            return min(int(number), 100)
        if number != texts[first]:
            # A "1" is the start of 100 or of 10-19: go with the nearer one.
            return 100 if number == "1" and chosen >= 55 else int(number) * 10
        if len(written) != 2:
            return chosen
        second = _digits(tokens[first + 1][1]) or {written[1]: 1.0}
        return int(number) * 10 + sum(int(d) * p for d, p in second.items())

    average = sum(value(number) * p for number, p in candidates.items())
    return max(0, min(100, round(average)))
