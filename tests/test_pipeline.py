from pathlib import Path

import pytest

from sales_call_analysis.hubspot import SearchPage
from sales_call_analysis.models import CallAnalysis, HubSpotCall, Transcript
from sales_call_analysis.pipeline import Pipeline
from sales_call_analysis.store import JobStore

SPEECH = " ".join(["word"] * 40)
ANALYSIS = CallAnalysis(
    summary="s",
    sentiment="neutral",
    customer_interest=50,
    objections=[],
    next_steps=[],
    close_likelihood=60,
)


def call(i: int, ts: int, deals=("d1",)) -> HubSpotCall:
    return HubSpotCall(
        id=str(i),
        timestamp_ms=ts,
        recording_url=f"https://rec/{i}",
        contact_ids=("c1",),
        deal_ids=deals,
    )


class FakeHubSpot:
    """Behaves like HubSpot's search: a call drops out once it has a status."""

    def __init__(self, calls, page_size=100):
        self.calls = {c.id: c for c in calls}
        self.status: dict[str, str] = {}
        self.page_size = page_size
        self.log: list[tuple] = []
        self.fail_on: dict[str, int] = {}  # operation -> failures left

    def _maybe_fail(self, op):
        if self.fail_on.get(op, 0) > 0:
            self.fail_on[op] -= 1
            raise RuntimeError(f"{op} broke")

    def search_pending_calls(self, since_ms, min_duration_ms):
        pending = sorted(
            (
                c
                for c in self.calls.values()
                if c.id not in self.status and c.timestamp_ms >= since_ms
            ),
            key=lambda c: c.timestamp_ms,
        )
        page = pending[: self.page_size]
        return SearchPage(calls=page, full=len(page) >= self.page_size)

    def download_recording(self, url, dest: Path, max_bytes):
        self._maybe_fail("download")
        dest.write_bytes(b"audio")
        return 5

    def create_note(self, c, analysis):
        self._maybe_fail("note")
        self.log.append(("note", c.id))
        return f"n{c.id}"

    def update_deal(self, deal_id, c, analysis):
        self._maybe_fail("deal")
        self.log.append(("deal", deal_id, c.id))
        return True

    def write_analysis(self, call_id, analysis, model):
        self._maybe_fail("write")
        self.log.append(("done", call_id))
        self.status[call_id] = "done"

    def mark_call(self, call_id, status, error):
        self._maybe_fail("mark")
        self.log.append((status, call_id))
        self.status[call_id] = status


class FakeTranscriber:
    def __init__(self, text=SPEECH):
        self.text = text
        self.calls = 0

    def transcribe(self, path):
        self.calls += 1
        assert path.exists()
        return Transcript(text=self.text, language="en", duration_seconds=60)


class FakeAnalyzer:
    name = "fake:model"

    def __init__(self):
        self.calls = 0

    def analyze(self, transcript):
        self.calls += 1
        return ANALYSIS


class Clock:
    def __init__(self):
        self.now = 2_000_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env(tmp_path):
    def make(calls, **kwargs):
        hub = FakeHubSpot(calls, page_size=kwargs.pop("page_size", 100))
        stt, llm, clock = FakeTranscriber(kwargs.pop("text", SPEECH)), FakeAnalyzer(), Clock()
        store = JobStore(":memory:", clock=clock)
        pipe = Pipeline(hub, stt, llm, store, tmp_path / "work", clock=clock, **kwargs)
        return pipe, hub, stt, llm, store, clock

    return make


NOW_MS = 2_000_000_000_000


def test_writes_note_and_deal_before_marking_call_done(env):
    pipe, hub, *_, store, _ = env([call(1, NOW_MS - 1000)])
    summary = pipe.run_once()
    assert summary.done == ["1"]
    assert hub.log == [("note", "1"), ("deal", "d1", "1"), ("done", "1")]
    assert store.get("1").status == "done"


def test_recording_is_deleted_after_transcription(env, tmp_path):
    pipe, *_ = env([call(1, NOW_MS)])
    pipe.run_once()
    assert list((tmp_path / "work").iterdir()) == []


def test_paging_by_timestamp_reaches_every_call(env):
    calls = [call(i, NOW_MS - 10_000 + i) for i in range(7)]
    pipe, hub, *_ = env(calls, page_size=3)
    summary = pipe.run_once()
    assert sorted(summary.done, key=int) == [str(i) for i in range(7)]


def test_retry_reuses_transcript_and_analysis_and_creates_one_note(env):
    pipe, hub, stt, llm, store, clock = env([call(1, NOW_MS)])
    hub.fail_on["write"] = 1  # HubSpot fails after the note and deal were written
    first = pipe.run_once()
    assert first.retrying == ["1"]
    assert "1" not in hub.status

    pipe.run_once()  # still inside the retry delay: nothing happens
    assert store.get("1").attempts == 1

    clock.now += 301
    second = pipe.run_once()
    assert second.done == ["1"]
    assert (stt.calls, llm.calls) == (1, 1)
    assert hub.log.count(("note", "1")) == 1


def test_gives_up_after_max_attempts_and_marks_failed(env):
    pipe, hub, stt, llm, store, clock = env([call(1, NOW_MS)], max_attempts=2)
    hub.fail_on["download"] = 5
    pipe.run_once()
    clock.now += 10_000
    summary = pipe.run_once()
    assert summary.failed == ["1"]
    assert hub.status["1"] == "failed"
    job = store.get("1")
    assert job.status == "failed" and "download broke" in job.last_error


def test_failed_mark_is_repaired_on_a_later_pass(env):
    pipe, hub, stt, llm, store, clock = env([call(1, NOW_MS)], max_attempts=1)
    hub.fail_on.update(download=1, mark=1)
    pipe.run_once()
    assert "1" not in hub.status  # HubSpot never heard it failed

    clock.now += 60
    assert pipe.run_once().repaired == []  # too soon: search may just be lagging
    clock.now += 600
    assert pipe.run_once().repaired == ["1"]
    assert hub.status["1"] == "failed"


def test_silent_recording_is_skipped_without_analysis(env):
    pipe, hub, stt, llm, store, _ = env([call(1, NOW_MS)], text="hello? hello")
    summary = pipe.run_once()
    assert summary.skipped == ["1"]
    assert hub.status["1"] == "skipped"
    assert llm.calls == 0


def test_call_without_contacts_or_deals_gets_no_note(env):
    lonely = HubSpotCall(id="1", timestamp_ms=NOW_MS, recording_url="https://rec/1")
    pipe, hub, *_ = env([lonely])
    pipe.run_once()
    assert hub.log == [("done", "1")]


def test_calls_older_than_lookback_are_ignored(env):
    pipe, hub, *_ = env([call(1, NOW_MS - 31 * 86_400_000)], lookback_days=30)
    assert pipe.run_once().done == []


def test_serve_keeps_going_when_hubspot_is_unreachable_at_startup(env):
    import threading

    from sales_call_analysis.pipeline import serve

    pipe, hub, *_ = env([call(1, NOW_MS)])
    attempts = []

    def prepare():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("no network yet")

    class StopAfterTwoWaits(threading.Event):
        waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 2:
                self.set()
            return self.is_set()

    stop = StopAfterTwoWaits()
    serve(pipe, 300, stop, prepare=prepare)
    assert len(attempts) == 2
    assert hub.status == {"1": "done"}


def test_old_transcripts_are_deleted_but_pending_ones_and_analyses_are_kept(env):
    pipe, hub, stt, llm, store, clock = env(
        [call(1, NOW_MS), call(2, NOW_MS + 1)], transcript_days=7
    )
    hub.fail_on["write"] = 1  # call 1 stays pending, call 2 finishes
    pipe.run_once()
    hub.calls.clear()

    clock.now += 7 * 86_400 - 60
    pipe.run_once()
    assert store.get("2").transcript == SPEECH

    clock.now += 120
    pipe.run_once()
    assert store.get("2").transcript is None
    assert store.get("2").analysis == ANALYSIS
    assert store.get("1").status == "pending"
    assert store.get("1").transcript == SPEECH


def test_transcripts_are_kept_unless_a_limit_is_set(env):
    pipe, hub, stt, llm, store, clock = env([call(1, NOW_MS)])
    pipe.run_once()
    clock.now += 1000 * 86_400
    pipe.run_once()
    assert store.get("1").transcript == SPEECH


def test_transcripts_are_deleted_while_hubspot_is_down(env, monkeypatch):
    pipe, hub, stt, llm, store, clock = env([call(1, NOW_MS)], transcript_days=7)
    pipe.run_once()
    clock.now += 8 * 86_400

    def down(*_):
        raise ConnectionError("HubSpot is down")

    monkeypatch.setattr(hub, "search_pending_calls", down)
    with pytest.raises(ConnectionError):
        pipe.run_once()
    assert store.get("1").transcript is None


def test_deleted_transcript_is_gone_from_the_database_files(tmp_path):
    clock = Clock()
    store = JobStore(tmp_path / "jobs.sqlite3", clock=clock)
    store.start("1")
    store.save_transcript("1", "very private words " * 500, {})
    store.finish("1", "done")
    assert store.purge_transcripts(clock.now + 1) == 1
    files = list(tmp_path.iterdir())
    assert files and not any(b"very private words" in f.read_bytes() for f in files)
    store.close()
