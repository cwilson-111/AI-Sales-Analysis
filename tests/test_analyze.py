import json

import pytest

from sales_call_analysis.analyze import AnalysisError, OllamaAnalyzer

GOOD = {
    "summary": "s",
    "sentiment": "positive",
    "customer_interest": 70,
    "objections": [],
    "next_steps": ["call back"],
    "close_likelihood": 80,
}


class FakeOllama:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        return {"message": {"content": self.answers.pop(0)}}


def test_context_grows_with_the_transcript_and_stops_at_the_limit():
    analyzer = OllamaAnalyzer("h", "m", max_ctx=32768, client=FakeOllama())
    assert analyzer.context_size("short call") == 8192
    assert analyzer.context_size("x" * 4 * 20_000) == 32768
    with pytest.raises(AnalysisError, match="SCA_OLLAMA_MAX_CTX"):
        analyzer.context_size("x" * 4 * 40_000)


def test_out_of_range_answer_is_asked_again():
    bad = json.dumps({**GOOD, "close_likelihood": 250})
    client = FakeOllama(bad, json.dumps(GOOD), "{}")  # the last is for the score
    result = OllamaAnalyzer("h", "m", 32768, client=client).analyze("transcript")
    assert result.close_likelihood == 80
    assert len(client.requests) == 3
    assert client.requests[0]["options"]["temperature"] == 0


def test_two_bad_answers_fail():
    client = FakeOllama("not json", "{}")
    with pytest.raises(AnalysisError, match="twice"):
        OllamaAnalyzer("h", "m", 32768, client=client).analyze("transcript")


def test_find_rep_returns_the_speaker_number():
    client = FakeOllama('{"sales_rep": "Speaker 2"}')
    assert OllamaAnalyzer("h", "m", 32768, client=client).find_rep("Speaker 1: hi") == 2


def test_an_unusable_rep_answer_is_an_analysis_error():
    client = FakeOllama('{"sales_rep": "both"}')
    with pytest.raises(AnalysisError, match="who the rep is"):
        OllamaAnalyzer("h", "m", 32768, client=client).find_rep("Speaker 1: hi")
