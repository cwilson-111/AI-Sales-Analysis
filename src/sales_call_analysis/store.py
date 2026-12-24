"""Local job journal: one row per HubSpot call plus an append-only event log.

HubSpot's ai_call_analysis_status is the source of truth for "finished". This
store remembers work in progress so a retry after a failure (HubSpot down, the
model crashed) reuses the transcript and analysis instead of redoing them, and
holds the transcripts, which contain customer details and stay on this machine.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import CallAnalysis

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    call_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,            -- pending, done, skipped, failed
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL,
    transcript TEXT,
    analysis_json TEXT,
    model TEXT,
    note_id TEXT,
    last_error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS events_call ON events (call_id, id);
"""

FINISHED = ("done", "skipped", "failed")


@dataclass(frozen=True)
class Job:
    call_id: str
    status: str
    attempts: int
    next_attempt_at: float | None
    transcript: str | None
    analysis: CallAnalysis | None
    model: str | None
    note_id: str | None
    last_error: str | None
    updated_at: float


class JobStore:
    def __init__(self, path: Path | str, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        # Overwrite deleted text instead of leaving it in the file's free space.
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def _event(self, call_id: str, kind: str, detail: Any = None, now: float | None = None) -> None:
        self._db.execute(
            "INSERT INTO events (call_id, at, kind, detail) VALUES (?, ?, ?, ?)",
            (call_id, now or self._clock(), kind, None if detail is None else json.dumps(detail)),
        )

    def get(self, call_id: str) -> Job | None:
        row = self._db.execute("SELECT * FROM jobs WHERE call_id = ?", (call_id,)).fetchone()
        return _job(row) if row else None

    def is_due(self, call_id: str, now: float) -> bool:
        """Whether a call should be worked on now: not finished, not waiting
        out a retry delay."""
        job = self.get(call_id)
        if job is None:
            return True
        if job.status in FINISHED:
            return False
        return job.next_attempt_at is None or job.next_attempt_at <= now

    def start(self, call_id: str, now: float | None = None) -> Job:
        now = now or self._clock()
        self._db.execute(
            """INSERT INTO jobs (call_id, status, attempts, created_at, updated_at)
               VALUES (?, 'pending', 1, ?, ?)
               ON CONFLICT (call_id) DO UPDATE SET
                   status = 'pending', attempts = attempts + 1, updated_at = excluded.updated_at""",
            (call_id, now, now),
        )
        job = self.get(call_id)
        assert job is not None
        self._event(call_id, "started", {"attempt": job.attempts}, now)
        return job

    def save_transcript(self, call_id: str, transcript: str, detail: dict[str, Any]) -> None:
        self._db.execute(
            "UPDATE jobs SET transcript = ?, updated_at = ? WHERE call_id = ?",
            (transcript, self._clock(), call_id),
        )
        self._event(call_id, "transcribed", detail)

    def save_analysis(self, call_id: str, analysis: CallAnalysis, model: str) -> None:
        self._db.execute(
            "UPDATE jobs SET analysis_json = ?, model = ?, updated_at = ? WHERE call_id = ?",
            (analysis.model_dump_json(), model, self._clock(), call_id),
        )
        self._event(call_id, "analyzed", {"model": model})

    def save_note(self, call_id: str, note_id: str) -> None:
        self._db.execute(
            "UPDATE jobs SET note_id = ?, updated_at = ? WHERE call_id = ?",
            (note_id, self._clock(), call_id),
        )
        self._event(call_id, "note_created", {"note_id": note_id})

    def finish(self, call_id: str, status: str, detail: Any = None) -> None:
        if status not in FINISHED:
            raise ValueError(f"not a finished status: {status}")
        self._db.execute(
            "UPDATE jobs SET status = ?, next_attempt_at = NULL, updated_at = ? WHERE call_id = ?",
            (status, self._clock(), call_id),
        )
        self._event(call_id, status, detail)

    def retry_later(self, call_id: str, error: str, at: float) -> None:
        self._db.execute(
            """UPDATE jobs SET status = 'pending', last_error = ?, next_attempt_at = ?,
               updated_at = ? WHERE call_id = ?""",
            (error, at, self._clock(), call_id),
        )
        self._event(call_id, "error", {"error": error, "retry_at": at})

    def record_error(self, call_id: str, error: str) -> None:
        self._db.execute(
            "UPDATE jobs SET last_error = ?, updated_at = ? WHERE call_id = ?",
            (error, self._clock(), call_id),
        )

    def reset(self, call_id: str) -> None:
        """Forget a call's attempts and cached results so it starts over."""
        self._db.execute("DELETE FROM jobs WHERE call_id = ?", (call_id,))
        self._event(call_id, "reset")

    def purge_transcripts(self, finished_before: float) -> int:
        """Delete the transcripts of calls that finished before a time. Calls
        still being worked on keep theirs, and every call keeps its analysis."""
        rows = self._db.execute(
            """SELECT call_id FROM jobs WHERE transcript IS NOT NULL
               AND status IN ('done', 'skipped', 'failed') AND updated_at < ?""",
            (finished_before,),
        ).fetchall()
        for row in rows:
            # updated_at stays as it is: it says when the call finished.
            self._db.execute("UPDATE jobs SET transcript = NULL WHERE call_id = ?", (row[0],))
            self._event(row[0], "transcript_deleted")
        if rows:
            # The write-ahead log would otherwise still hold the old text.
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        return len(rows)

    def counts(self) -> dict[str, int]:
        rows = self._db.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        return {row["status"]: row["n"] for row in rows}

    def recent(self, limit: int = 20) -> list[Job]:
        rows = self._db.execute("SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,))
        return [_job(row) for row in rows]

    def events(self, call_id: str) -> list[tuple[float, str, Any]]:
        rows = self._db.execute(
            "SELECT at, kind, detail FROM events WHERE call_id = ? ORDER BY id", (call_id,)
        )
        return [
            (r["at"], r["kind"], json.loads(r["detail"]) if r["detail"] else None) for r in rows
        ]


def _job(row: sqlite3.Row) -> Job:
    analysis = row["analysis_json"]
    return Job(
        call_id=row["call_id"],
        status=row["status"],
        attempts=row["attempts"],
        next_attempt_at=row["next_attempt_at"],
        transcript=row["transcript"],
        analysis=CallAnalysis.model_validate_json(analysis) if analysis else None,
        model=row["model"],
        note_id=row["note_id"],
        last_error=row["last_error"],
        updated_at=row["updated_at"],
    )
