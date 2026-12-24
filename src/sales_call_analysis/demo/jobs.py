"""The demo's calls: analyzed one at a time, kept in memory only."""

from __future__ import annotations

import json
import logging
import queue
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from ..analyze import AnalysisError
from ..models import CallAnalysis, Transcript
from ..pipeline import MIN_WORDS, SpeechToText

log = logging.getLogger(__name__)

SAMPLES_DIR = Path(__file__).parent / "samples"
# Finished calls kept in memory; the oldest is forgotten first.
KEEP = 20

Status = Literal["waiting", "listening", "reading", "done", "failed"]


class CallAnalyzer(Protocol):
    @property
    def name(self) -> str: ...

    def analyze(self, transcript: str) -> CallAnalysis: ...


class BusyError(Exception):
    pass


@dataclass
class DemoCall:
    id: str
    title: str
    status: Status
    result: dict[str, Any] | None = None
    error: str | None = None


def result_of(
    transcript: Transcript, analysis: CallAnalysis, model: str, seconds: float
) -> dict[str, Any]:
    """What the page shows for one call."""
    return {
        "analysis": analysis.model_dump(),
        "turns": [asdict(turn) for turn in transcript.turns],
        "transcript": transcript.text,
        "duration_seconds": round(transcript.duration_seconds, 1),
        "took_seconds": round(seconds, 1),
        "model": model,
    }


def load_samples(folder: Path = SAMPLES_DIR) -> list[dict[str, Any]]:
    """Made-up calls with the results the service really gave them."""
    samples = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")]
    return sorted(samples, key=lambda s: -s["result"]["analysis"]["close_likelihood"])


class CallQueue:
    def __init__(self, transcriber: SpeechToText, analyzer: CallAnalyzer, waiting: int = 5) -> None:
        self._transcriber = transcriber
        self._analyzer = analyzer
        self._calls: OrderedDict[str, DemoCall] = OrderedDict()
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[DemoCall, Path]] = queue.Queue(maxsize=waiting)

    def start(self) -> None:
        threading.Thread(target=self._work, name="demo-calls", daemon=True).start()

    def add(self, title: str, audio: Path) -> str:
        """Queue a recording. From here on the queue owns the file and deletes it."""
        call = DemoCall(secrets.token_urlsafe(12), title, "waiting")
        with self._lock:
            try:
                self._queue.put_nowait((call, audio))
            except queue.Full:
                raise BusyError("Several calls are already waiting. Try again shortly.") from None
            self._calls[call.id] = call
            finished = [c.id for c in self._calls.values() if c.status in ("done", "failed")]
            for old in finished[: max(0, len(self._calls) - KEEP)]:
                del self._calls[old]
        return call.id

    def get(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            call = self._calls.get(call_id)
            return asdict(call) if call else None

    def _work(self) -> None:
        while True:
            self.run_next()

    def run_next(self) -> None:
        """Analyze the next waiting call (waits for one)."""
        call, audio = self._queue.get()
        try:
            result = self._analyze(call, audio)
            self._set(call, "done", result=result)
        except Exception as exc:
            log.exception("the demo call failed")
            self._set(call, "failed", error=_explain(call.status, exc))
        finally:
            audio.unlink(missing_ok=True)

    def _analyze(self, call: DemoCall, audio: Path) -> dict[str, Any]:
        started = time.monotonic()
        self._set(call, "listening")
        transcript = self._transcriber.transcribe(audio)
        if transcript.word_count < MIN_WORDS:
            raise AnalysisError("There is too little speech in this recording to analyze.")
        self._set(call, "reading")
        analysis = self._analyzer.analyze(transcript.text)
        return result_of(transcript, analysis, self._analyzer.name, time.monotonic() - started)

    def _set(
        self,
        call: DemoCall,
        status: Status,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            call.status, call.result, call.error = status, result, error


def _explain(stage: Status, exc: Exception) -> str:
    if isinstance(exc, ConnectionError):
        return "The language model isn't reachable. Start Ollama and try again."
    if isinstance(exc, AnalysisError):
        return str(exc)
    if stage == "listening":
        return "This file couldn't be read as a recording. Try an MP3, WAV or M4A file."
    return "The analysis failed. The window where the demo is running shows why."
