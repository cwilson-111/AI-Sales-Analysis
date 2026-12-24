import http.client
import json
import threading
import time

import pytest

from sales_call_analysis.demo.jobs import BusyError, CallQueue, load_samples
from sales_call_analysis.demo.server import DemoServer
from sales_call_analysis.models import CallAnalysis, SpokenTurn, Transcript

ANALYSIS = CallAnalysis(
    summary="s",
    sentiment="neutral",
    customer_interest=40,
    objections=["Price"],
    next_steps=[],
    close_likelihood=35,
)
HEARD = Transcript("Rep: hello " * 10, "en", 12.0, (), (SpokenTurn("Rep", "hello", 0.5),))
UPLOAD = {"X-SCA-Demo": "1", "X-File-Name": "my%20call.mp3"}


class FakeTranscriber:
    def __init__(self, answer=HEARD):
        self.answer = answer
        self.received = []

    def transcribe(self, path):
        self.received.append(path.read_bytes())
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class FakeAnalyzer:
    name = "fake:model"

    def __init__(self, error=None):
        self.error = error

    def analyze(self, transcript):
        if self.error:
            raise self.error
        return ANALYSIS


def run_one(tmp_path, transcriber, analyzer=None):
    calls = CallQueue(transcriber, analyzer or FakeAnalyzer())
    audio = tmp_path / "a.recording"
    audio.write_bytes(b"sound")
    call_id = calls.add("Call", audio)
    calls.run_next()
    assert not audio.exists()  # deleted however it went
    return calls.get(call_id)


def test_a_call_is_analyzed_and_its_recording_deleted(tmp_path):
    call = run_one(tmp_path, FakeTranscriber())
    assert call["status"] == "done"
    assert call["result"]["analysis"]["close_likelihood"] == 35
    assert call["result"]["turns"] == [{"speaker": "Rep", "text": "hello", "start": 0.5}]


@pytest.mark.parametrize(
    ("transcriber", "analyzer", "message"),
    [
        (FakeTranscriber(ValueError("C:/secret")), None, "couldn't be read as a recording"),
        (FakeTranscriber(Transcript("too short", "en", 1.0)), None, "too little speech"),
        (FakeTranscriber(), FakeAnalyzer(ConnectionError("refused")), "Start Ollama"),
        (FakeTranscriber(), FakeAnalyzer(RuntimeError("C:/secret")), "analysis failed"),
    ],
)
def test_failures_are_explained_without_internals(tmp_path, transcriber, analyzer, message):
    call = run_one(tmp_path, transcriber, analyzer)
    assert call["status"] == "failed"
    assert message in call["error"]
    assert "secret" not in call["error"]


def test_a_full_queue_refuses_more(tmp_path):
    calls = CallQueue(FakeTranscriber(), FakeAnalyzer(), waiting=1)
    calls.add("one", tmp_path / "1")
    with pytest.raises(BusyError):
        calls.add("two", tmp_path / "2")


@pytest.fixture
def demo(tmp_path):
    transcriber = FakeTranscriber()
    calls = CallQueue(transcriber, FakeAnalyzer())
    calls.start()
    server = DemoServer(0, calls, tmp_path / "work", max_bytes=1000)
    server.transcriber = transcriber
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        return response, response.read()
    finally:
        connection.close()


def test_upload_to_result(demo):
    response, body = ask(demo, "POST", "/api/calls", b"sound", UPLOAD)
    assert response.status == 202
    call_id = json.loads(body)["id"]
    deadline = time.monotonic() + 10
    while True:
        call = json.loads(ask(demo, "GET", f"/api/calls/{call_id}")[1])
        if call["status"] == "done" or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    assert (call["status"], call["title"]) == ("done", "my call.mp3")
    assert demo.transcriber.received == [b"sound"]


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        (b"sound", {}, 403),  # another website's form or fetch
        (b"sound", {**UPLOAD, "Host": "evil.example"}, 403),
        (b"", UPLOAD, 400),
        (None, {**UPLOAD, "Content-Length": "5000"}, 413),
        (None, {**UPLOAD, "Content-Length": "-1"}, 400),
    ],
)
def test_uploads_that_are_refused(demo, body, headers, status):
    assert ask(demo, "POST", "/api/calls", body, headers)[0].status == status
    assert demo.transcriber.received == []


def test_pages_and_unknown_paths(demo):
    response, body = ask(demo, "GET", "/")
    assert response.status == 200
    assert b"Drop a call here" in body
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    for path in ("/../server.py", "/..%2fserver.py", "/server.py", "/api/calls/nope"):
        assert ask(demo, "GET", path)[0].status == 404
    assert ask(demo, "GET", "/api/samples", headers={"Host": "evil.example"})[0].status == 403


def test_the_samples_have_everything_the_page_shows():
    samples = load_samples()
    assert len(samples) == 3
    for sample in samples:
        CallAnalysis.model_validate(sample["result"]["analysis"])
        assert {turn["speaker"] for turn in sample["result"]["turns"]} == {"Rep", "Customer"}
        assert sample["title"]


def test_the_voice_process_passes_errors_back_and_survives_them(tmp_path):
    from sales_call_analysis.demo.separate import SeparateDiarizer

    (tmp_path / "pyannote-segmentation-3-0.onnx").write_bytes(b"not a model")
    (tmp_path / "campplus_sv_en_voxceleb_16k.onnx").write_bytes(b"not a model")
    diarizer = SeparateDiarizer(tmp_path)
    for _ in range(2):
        with pytest.raises(Exception, match="."):
            diarizer.segments(tmp_path / "missing.wav")


def test_recordings_left_behind_are_deleted_on_start_and_stop(tmp_path):
    calls = CallQueue(FakeTranscriber(), FakeAnalyzer())
    left, service = tmp_path / "demo-old.recording", tmp_path / "123.recording"
    left.write_bytes(b"sound")
    service.write_bytes(b"sound")
    server = DemoServer(0, calls, tmp_path, max_bytes=1000)
    assert not left.exists()
    left.write_bytes(b"sound")
    server.server_close()
    assert not left.exists()
    assert service.exists()  # belongs to `sca run`
