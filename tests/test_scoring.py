import json
import math
from types import SimpleNamespace

import pytest

from sales_call_analysis.analyze import OllamaAnalyzer
from sales_call_analysis.scoring import average_score


def token(text, **candidates):
    """`token("7", _7=0.5, _8=0.5)`: a token and its candidates' probabilities."""
    named = {k.lstrip("_"): math.log(p) for k, p in candidates.items()}
    return text, named or {text: 0.0}


KEY = token('":')
END = token("\n")


def test_a_near_tie_gives_almost_the_same_score_whichever_side_wins():
    zero = token("0", _0=1.0)
    seven = average_score([KEY, token("7", _7=0.501, _8=0.499), zero, END])
    eight = average_score([KEY, token("8", _7=0.499, _8=0.501), zero, END])
    assert seven == eight == 75


def test_the_second_digit_is_averaged_too():
    assert average_score([token("8", _8=1.0), token("5", _5=0.5, _0=0.5), END]) == 82


def test_whole_number_tokens():
    assert average_score([token("80", _80=0.5, _70=0.25, _90=0.25), END]) == 80


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([token("0", _0=1.0), END], 0),
        ([token("5", _5=1.0), END], 5),
        ([token("1", _1=1.0), token("0"), token("0"), END], 100),
        ([token("1", _1=1.0), token("0", _0=1.0), END], 10),
        # Next to 90 a "1" means 100; next to 20 it means 10.
        ([token("9", _9=0.5, _1=0.5), token("0", _0=1.0), END], 95),
        ([token("2", _2=0.5, _1=0.5), token("0", _0=1.0), END], 15),
    ],
)
def test_edges(tokens, expected):
    assert average_score(tokens) == expected


@pytest.mark.parametrize(
    "tokens",
    [
        [],
        [KEY, END],
        [("8", {}), ("0", {})],
        [token("2", _2=1.0), token("5", _5=1.0), token("0", _0=1.0)],
    ],
)
def test_no_usable_number_gives_none(tokens):
    assert average_score(tokens) is None


ANSWER = {
    "summary": "s",
    "sentiment": "positive",
    "customer_interest": 70,
    "objections": [],
    "next_steps": [],
    "close_likelihood": 85,
}


class Reply(dict):
    logprobs = None


class FakeOllama:
    def __init__(self, tokens):
        self.tokens = tokens

    def chat(self, **kwargs):
        reply = Reply(message={"content": json.dumps(ANSWER)})
        if kwargs.get("logprobs"):
            reply.logprobs = [
                SimpleNamespace(
                    token=text,
                    top_logprobs=[SimpleNamespace(token=t, logprob=p) for t, p in found.items()],
                )
                for text, found in self.tokens
            ]
        return reply


def test_the_analyzer_uses_the_average_and_keeps_the_rest():
    tokens = [token("7", _7=0.5, _8=0.5), token("0", _0=1.0), END]
    result = OllamaAnalyzer("h", "m", 32768, client=FakeOllama(tokens)).analyze("call")
    assert result.model_dump() == {**ANSWER, "close_likelihood": 75}


def test_without_probabilities_the_models_own_score_is_kept():
    result = OllamaAnalyzer("h", "m", 32768, client=FakeOllama([])).analyze("call")
    assert result.close_likelihood == 85
