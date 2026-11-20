import json

import pytest

from sales_call_analysis.evals.records import (
    DatasetError,
    conversation_to_transcript,
    load_private_file,
    text_features,
)
from sales_call_analysis.evals.sampling import balanced_sample, random_subset

TURNS = [
    {"speaker": "customer", "message": "hey, quick q... what's the price? \ud83d\ude05"},
    {"speaker": "sales_rep", "message": "It's $500 a month. *pauses* . Want a demo?"},
    {"speaker": "customer", "message": "  "},
    {"speaker": "customer", "message": "Sure,\n send   it over \U0001f44d\u200d"},
]


def test_plain_transcript_looks_like_whisper_output():
    assert conversation_to_transcript(TURNS) == (
        "hey, quick q... what's the price? It's $500 a month. Want a demo? Sure, send it over"
    )


def test_labelled_transcript_names_the_speakers():
    assert conversation_to_transcript(TURNS, "labelled").splitlines() == [
        "Customer: hey, quick q... what's the price?",
        "Rep: It's $500 a month. Want a demo?",
        "Customer: Sure, send it over",
    ]


def test_unknown_format_is_refused():
    with pytest.raises(ValueError):
        conversation_to_transcript(TURNS, "srt")  # type: ignore[arg-type]


def test_private_jsonl(tmp_path):
    path = tmp_path / "deals.jsonl"
    rows = [
        {"id": "a", "transcript": "won call", "outcome": 1},
        {"id": "b", "transcript": "lost call", "outcome": 0, "deal": "ignored"},
        {"id": "c", "transcript": "open deal", "outcome": None},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    records = load_private_file(path)
    assert [(r.id, r.outcome, r.source) for r in records] == [
        ("a", 1, "file:deals.jsonl"),
        ("b", 0, "file:deals.jsonl"),
        ("c", None, "file:deals.jsonl"),
    ]


def test_private_csv_with_long_transcripts(tmp_path):
    path = tmp_path / "deals.csv"
    long_text = "word " * 50_000
    path.write_text(
        f'id,transcript,outcome\n1,"{long_text}",1\n2,"short, with a comma",\n',
        encoding="utf-8-sig",
    )
    records = load_private_file(path)
    assert [(r.id, r.outcome) for r in records] == [("1", 1), ("2", None)]
    assert records[1].transcript == "short, with a comma"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"id": "a", "transcript": "t", "outcome": "won"}', "outcome must be 0, 1"),
        ('{"id": "a", "transcript": "t", "outcome": 2}', "outcome must be 0, 1"),
        ('{"id": "a", "transcript": ""}', "missing transcript"),
        ('{"id": "a", "transcript": "t"}\n{"id": "a", "transcript": "u"}', "duplicate id"),
        ("not json", "not JSON"),
    ],
)
def test_private_file_errors(tmp_path, content, message):
    path = tmp_path / "deals.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        load_private_file(path)


def test_keyword_features():
    features = text_features("We can SIGN the contract, but it\u2019s too expensive. Not sure.")
    # +sign +contract -"too expensive" (not counted again as "expensive") -"not sure"
    assert features == {"chars": 59, "words": 11, "keyword_score": 0}


def test_balanced_sample_alternates_and_nests():
    items = [(f"id{i:03}", i % 3 == 0) for i in range(60)]

    def sample(n, seed=5):
        return balanced_sample(items, n, seed, outcome=lambda x: int(x[1]), key=lambda x: x[0])

    small, large = sample(6), sample(16)
    assert [int(x[1]) for x in small] == [1, 0, 1, 0, 1, 0]
    assert large[:6] == small
    assert sample(16) == large
    assert sample(16, seed=6) != large
    with pytest.raises(ValueError, match="even"):
        sample(5)
    with pytest.raises(ValueError, match="only 20"):
        sample(42)


def test_random_subset():
    items = list(range(10))
    assert random_subset(items, None, 1) == items
    assert random_subset(items, 4, 1) == random_subset(items, 6, 1)[:4]
    assert sorted(random_subset(items, 10, 1)) == items
