"""The common evaluation record, transcript formatting, the private-file
adapter and the text features the baselines use."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

TranscriptFormat = Literal["plain", "labelled"]


class DatasetError(Exception):
    pass


@dataclass(frozen=True)
class EvalRecord:
    id: str
    transcript: str
    # 1 = won / converted, 0 = lost, None = unknown (consistency only).
    outcome: int | None
    source: str


# Speaker names in labelled transcripts.
_SPEAKERS = {"sales_rep": "Rep", "customer": "Customer"}


# Stage directions the generator wrote in, like "*pauses*" or "*brief silence*",
# with the lone "." that sometimes follows them ("*pauses* . It ...").
_STAGE_DIRECTION = re.compile(r"\*[^*\n]{1,60}\*(?:\s*[.,](?![.\w]))?")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:])")


def _speech_only(text: str) -> str:
    """What a speech recognizer could have produced from `text`: no stage
    directions, emoji or other pictographs, single spaces."""
    text = _STAGE_DIRECTION.sub(" ", text)
    text = "".join(
        " " if unicodedata.category(ch) in ("So", "Sk", "Cs", "Co") else ch for ch in text
    )
    text = text.replace("\u200d", "").replace("\ufe0f", "")
    text = " ".join(text.split())
    # "silence* ." leaves " ." behind; a bare "." at the start goes too.
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.lstrip(".,;: ")


def conversation_to_transcript(
    turns: Sequence[dict[str, Any]], fmt: TranscriptFormat = "plain"
) -> str:
    """Turn `[{"speaker": ..., "message": ...}]` into a transcript.

    "plain" looks like the service's Whisper output: every turn's words joined
    by single spaces, no speaker labels, no line breaks (transcribe.py joins
    segments the same way). "labelled" puts each turn on its own line as
    `Rep: ...` / `Customer: ...`, for the speaker-label comparison (P1-2).
    """
    if fmt not in ("plain", "labelled"):
        raise ValueError(f"unknown transcript format {fmt!r}")
    parts: list[str] = []
    for turn in turns:
        message = _speech_only(str(turn.get("message", "")))
        if not message:
            continue
        if fmt == "labelled":
            speaker = str(turn.get("speaker", "")).strip()
            label = _SPEAKERS.get(speaker, speaker.replace("_", " ").title() or "Unknown")
            parts.append(f"{label}: {message}")
        else:
            parts.append(message)
    return ("\n" if fmt == "labelled" else " ").join(parts)


def _parse_outcome(value: Any, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    text = str(value).strip()
    if text == "":
        return None
    if text in ("0", "1"):
        return int(text)
    raise DatasetError(f"{where}: outcome must be 0, 1 or empty, got {value!r}")


def _rows_from_file(path: Path) -> Iterable[tuple[str, dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"{path.name} line {number}: not JSON ({exc})") from exc
                if not isinstance(row, dict):
                    raise DatasetError(f"{path.name} line {number}: expected a JSON object")
                yield f"{path.name} line {number}", row
    elif suffix == ".csv":
        # Transcripts are longer than the csv module's default field limit.
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for number, row in enumerate(csv.DictReader(handle), 2):
                yield f"{path.name} row {number}", dict(row)
    else:
        raise DatasetError(f"{path.name}: expected a .jsonl or .csv file")


def load_private_file(path: Path) -> list[EvalRecord]:
    """Read `{id, transcript, outcome}` rows from a JSONL or CSV file.

    outcome is 1 (closed won), 0 (closed lost) or empty/null (still open;
    used for consistency only). Other columns are ignored.
    """
    records: list[EvalRecord] = []
    seen: set[str] = set()
    for where, row in _rows_from_file(path):
        missing = [key for key in ("id", "transcript") if not str(row.get(key) or "").strip()]
        if missing:
            raise DatasetError(f"{where}: missing {', '.join(missing)}")
        record_id = str(row["id"]).strip()
        if record_id in seen:
            raise DatasetError(f"{where}: duplicate id {record_id!r}")
        seen.add(record_id)
        records.append(
            EvalRecord(
                id=record_id,
                transcript=str(row["transcript"]).strip(),
                outcome=_parse_outcome(row.get("outcome"), where),
                source=f"file:{path.name}",
            )
        )
    if not records:
        raise DatasetError(f"{path.name}: no rows")
    return records


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# A fixed, generic lexicon for the keyword baseline. Chosen before looking at
# any outcomes and deliberately not tuned on the evaluation data.
POSITIVE_PHRASES = (
    "sign",
    "contract",
    "trial",
    "demo",
    "next step",
    "next steps",
    "schedule",
    "sounds good",
    "let's do it",
    "move forward",
    "send over",
    "send me",
    "onboarding",
    "purchase",
    "get started",
)
NEGATIVE_PHRASES = (
    "not interested",
    "too expensive",
    "expensive",
    "budget",
    "not sure",
    "no thanks",
    "not a priority",
    "not the right time",
    "competitor",
    "think about it",
    "pass on",
    "can't afford",
)


def _phrase_pattern(phrases: Sequence[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})\b")


_POSITIVE = _phrase_pattern(POSITIVE_PHRASES)
_NEGATIVE = _phrase_pattern(NEGATIVE_PHRASES)


def text_features(transcript: str) -> dict[str, int]:
    """Cheap features for the baselines: length and a keyword score
    (positive minus negative phrase hits, case-insensitive)."""
    lowered = transcript.lower().replace("\u2019", "'")
    return {
        "chars": len(transcript),
        "words": len(transcript.split()),
        "keyword_score": len(_POSITIVE.findall(lowered)) - len(_NEGATIVE.findall(lowered)),
    }


def transcript_sha256(transcript: str) -> str:
    return hashlib.sha256(transcript.encode("utf-8")).hexdigest()
