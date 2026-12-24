"""One pass over HubSpot: find recorded calls, analyze them, write back."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .analyze import Analyzer
from .hubspot import HubSpotClient
from .models import CallAnalysis, HubSpotCall, Transcript
from .store import Job, JobStore

log = logging.getLogger(__name__)

# A recording with less speech than this is a voicemail greeting or silence.
MIN_WORDS = 15
_RETRY_BASE_SECONDS = 300
_RETRY_MAX_SECONDS = 6 * 3600
# A finished call HubSpot still returns this long after we marked it means the
# mark never reached HubSpot; send it again. (Search lags writes by seconds.)
_REPAIR_AFTER_SECONDS = 600


class SpeechToText(Protocol):
    def transcribe(self, path: Path) -> Transcript: ...


@dataclass
class RunSummary:
    done: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    retrying: list[str] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"{len(self.done)} done, {len(self.skipped)} skipped, {len(self.failed)} failed, "
            f"{len(self.retrying)} to retry, {len(self.repaired)} re-marked"
        )


class Pipeline:
    def __init__(
        self,
        hubspot: HubSpotClient,
        transcriber: SpeechToText,
        analyzer: Analyzer,
        store: JobStore,
        work_dir: Path,
        *,
        lookback_days: int = 30,
        min_call_seconds: int = 30,
        max_attempts: int = 3,
        max_recording_bytes: int = 200 << 20,
        create_note: bool = True,
        update_deals: bool = True,
        transcript_days: int | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._hubspot = hubspot
        self._transcriber = transcriber
        self._analyzer = analyzer
        self._store = store
        self._work_dir = work_dir
        self._lookback_days = lookback_days
        self._min_call_ms = min_call_seconds * 1000
        self._max_attempts = max_attempts
        self._max_recording_bytes = max_recording_bytes
        self._create_note = create_note
        self._update_deals = update_deals
        self._transcript_days = transcript_days
        self._clock = clock

    def run_once(self, stop: threading.Event | None = None) -> RunSummary:
        """Work through every pending call, oldest first.

        Calls finished during the pass drop out of HubSpot's search, so
        paging is by timestamp (GTE the newest one seen), not by offset,
        which would skip calls as the result set shrinks.
        """
        self._purge_transcripts()
        summary = RunSummary()
        cursor = int((self._clock() - self._lookback_days * 86400) * 1000)
        seen: set[str] = set()
        while not (stop and stop.is_set()):
            page = self._hubspot.search_pending_calls(cursor, self._min_call_ms)
            new = [call for call in page.calls if call.id not in seen]
            for call in new:
                if stop and stop.is_set():
                    break
                seen.add(call.id)
                self._handle(call, summary)
            if not page.full or not new:
                break
            cursor = max(call.timestamp_ms for call in page.calls)
        return summary

    def _purge_transcripts(self) -> None:
        # Before HubSpot is contacted, so it happens even while HubSpot is down.
        if self._transcript_days is None:
            return
        deleted = self._store.purge_transcripts(self._clock() - self._transcript_days * 86400)
        if deleted:
            log.info("deleted %d transcripts older than %d days", deleted, self._transcript_days)

    def _handle(self, call: HubSpotCall, summary: RunSummary) -> None:
        now = self._clock()
        job = self._store.get(call.id)
        if job is not None and job.status in ("done", "skipped", "failed"):
            if now - job.updated_at > _REPAIR_AFTER_SECONDS:
                self._repair(job, summary)
            return
        if not self._store.is_due(call.id, now):
            return
        self._process(call, summary)

    def _repair(self, job: Job, summary: RunSummary) -> None:
        try:
            if job.status == "done" and job.analysis is not None:
                self._hubspot.write_analysis(job.call_id, job.analysis, job.model or "")
            else:
                self._hubspot.mark_call(job.call_id, job.status, job.last_error or "")
        except Exception:
            log.exception("call %s: re-marking as %s failed", job.call_id, job.status)
            return
        self._store.finish(job.call_id, job.status, {"repaired": True})
        summary.repaired.append(job.call_id)

    def _process(self, call: HubSpotCall, summary: RunSummary) -> None:
        job = self._store.start(call.id, self._clock())
        log.info("call %s: attempt %d", call.id, job.attempts)
        try:
            transcript = job.transcript
            if transcript is None:
                transcript = self._transcribe(call)
            if len(transcript.split()) < MIN_WORDS:
                reason = f"recording has {len(transcript.split())} words of speech"
                self._hubspot.mark_call(call.id, "skipped", reason)
                self._store.finish(call.id, "skipped", {"reason": reason})
                summary.skipped.append(call.id)
                log.info("call %s: skipped, %s", call.id, reason)
                return
            analysis = job.analysis
            if analysis is None:
                analysis = self._analyzer.analyze(transcript)
                self._store.save_analysis(call.id, analysis, self._analyzer.name)
            self._write_back(call, analysis, job.note_id)
        except Exception as exc:
            self._failed(call, job.attempts, exc, summary)
            return
        self._store.finish(call.id, "done", {"close_likelihood": analysis.close_likelihood})
        summary.done.append(call.id)
        log.info("call %s: done, close likelihood %d", call.id, analysis.close_likelihood)

    def _transcribe(self, call: HubSpotCall) -> str:
        self._work_dir.mkdir(parents=True, exist_ok=True)
        audio = self._work_dir / f"{call.id}.recording"
        try:
            size = self._hubspot.download_recording(
                call.recording_url, audio, self._max_recording_bytes
            )
            started = time.monotonic()
            result = self._transcriber.transcribe(audio)
        finally:
            audio.unlink(missing_ok=True)
        self._store.save_transcript(
            call.id,
            result.text,
            {
                "bytes": size,
                "audio_seconds": round(result.duration_seconds, 1),
                "took_seconds": round(time.monotonic() - started, 1),
                "language": result.language,
            },
        )
        return result.text

    def _write_back(self, call: HubSpotCall, analysis: CallAnalysis, note_id: str | None) -> None:
        # The call's status goes last: until it's set, HubSpot keeps returning
        # the call, so a failure part-way is retried. The note is created once
        # (its ID is kept) and the deal update is safe to repeat.
        if self._create_note and note_id is None and (call.contact_ids or call.deal_ids):
            self._store.save_note(call.id, self._hubspot.create_note(call, analysis))
        if self._update_deals:
            for deal_id in call.deal_ids:
                self._hubspot.update_deal(deal_id, call, analysis)
        self._hubspot.write_analysis(call.id, analysis, self._analyzer.name)

    def _failed(
        self, call: HubSpotCall, attempts: int, exc: Exception, summary: RunSummary
    ) -> None:
        error = f"{type(exc).__name__}: {exc}"
        if attempts < self._max_attempts:
            delay = min(_RETRY_BASE_SECONDS * 2 ** (attempts - 1), _RETRY_MAX_SECONDS)
            self._store.retry_later(call.id, error, self._clock() + delay)
            summary.retrying.append(call.id)
            log.warning(
                "call %s: attempt %d failed, retrying in %d s: %s", call.id, attempts, delay, error
            )
            return
        self._store.record_error(call.id, error)
        self._store.finish(call.id, "failed", {"error": error})
        summary.failed.append(call.id)
        log.error("call %s: giving up after %d attempts: %s", call.id, attempts, error)
        try:
            self._hubspot.mark_call(call.id, "failed", error)
        except Exception:
            # Retried by _repair on a later pass.
            log.exception("call %s: marking it failed in HubSpot didn't work", call.id)


def serve(
    pipeline: Pipeline,
    interval_seconds: int,
    stop: threading.Event,
    prepare: Callable[[], object] | None = None,
) -> None:
    """Run passes until `stop` is set. An error (HubSpot down, no network
    yet after logon) is logged and retried on the next pass rather than
    ending the process: the scheduled task doesn't restart a process that
    exits with an error. `prepare` runs before the first pass until it succeeds."""
    prepared = prepare is None
    while not stop.is_set():
        try:
            if not prepared:
                assert prepare is not None
                prepare()
                prepared = True
            summary = pipeline.run_once(stop)
            log.info("pass finished: %s", summary)
        except Exception:
            log.exception("pass failed")
        stop.wait(interval_seconds)
