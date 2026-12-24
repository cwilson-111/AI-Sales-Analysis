import hashlib
import io
import tarfile
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx

from sales_call_analysis.analyze import AnalysisError
from sales_call_analysis.models import Transcript, Word
from sales_call_analysis.speakers import (
    LabellingTranscriber,
    ModelFile,
    Segment,
    SpeakerError,
    Turn,
    fetch_model,
    split_voices,
    to_turns,
)


def words(*items):
    return [Word(text, start, end) for text, start, end in items]


def test_words_go_to_the_voice_they_overlap_most():
    said = words((" Hi", 0.0, 0.4), (" there.", 0.4, 1.1), (" Hello!", 1.0, 1.6))
    turns = to_turns(said, [Segment(0, 1.0, 0), Segment(1.0, 2, 1)])
    assert turns == [Turn(0, "Hi there."), Turn(1, "Hello!")]


def test_a_word_outside_every_segment_goes_to_the_nearest_voice():
    said = words((" one", 0, 1), (" two", 1.2, 1.4), (" three", 5, 6))
    turns = to_turns(said, [Segment(0, 1, 0), Segment(5, 6, 1)])
    assert turns == [Turn(0, "one two"), Turn(1, "three")]


def test_no_segments_give_no_turns():
    assert to_turns(words((" hi", 0, 1)), []) == []


SAID = tuple(Word(f" w{i}", i, i + 1) for i in range(20))
PLAIN = Transcript("plain words " * 10, "en", 20.0, SAID)


class FakeTranscriber:
    def __init__(self, transcript=PLAIN):
        self.transcript = transcript

    def transcribe(self, path):
        return self.transcript


class FakeDiarizer:
    def __init__(self, segments):
        self.found = segments
        self.calls = 0

    def segments(self, path):
        self.calls += 1
        if isinstance(self.found, Exception):
            raise self.found
        return self.found


class FakeRepFinder:
    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    def find_rep(self, transcript):
        self.asked.append(transcript)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


TWO = [Segment(0, 10, 1), Segment(10, 20, 0)]


def label(segments=TWO, rep=1, transcript=PLAIN):
    diarizer, finder = FakeDiarizer(segments), FakeRepFinder(rep)
    result = LabellingTranscriber(FakeTranscriber(transcript), diarizer, finder).transcribe(
        Path("call.wav")
    )
    return result, diarizer, finder


@pytest.mark.parametrize(("rep", "first"), [(1, "Customer"), (2, "Rep")])
def test_the_chosen_voice_is_named_rep_and_the_other_customer(rep, first):
    # Speaker 1 is voice 0, which talks second here.
    result, _, finder = label(rep=rep)
    lines = result.text.splitlines()
    assert finder.asked[0].startswith("Speaker 2: w0 w1")
    assert lines[0].startswith(f"{first}: w0 w1") and len(lines) == 2
    assert {line.split(":")[0] for line in lines} == {"Rep", "Customer"}
    assert result.duration_seconds == 20.0


@pytest.mark.parametrize(
    "case",
    [
        {"segments": RuntimeError("model broke")},
        {"segments": []},
        {"segments": [Segment(0, 20, 0)]},
        {"rep": AnalysisError("no usable answer")},
    ],
)
def test_without_usable_labels_the_plain_transcript_is_kept(case):
    assert label(**case)[0] is PLAIN


def test_an_unreachable_language_model_is_an_error_so_the_call_is_retried():
    with pytest.raises(ConnectionError):
        label(rep=ConnectionError("Ollama is not running"))


def test_near_silent_recordings_are_not_labelled():
    # Labels would count as words and hide that nothing was said.
    quiet = Transcript("hello? hello", "en", 5.0, SAID[:2])
    result, diarizer, _ = label(transcript=quiet)
    assert result is quiet and diarizer.calls == 0


def _archive(member, data):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        info = tarfile.TarInfo(member)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@respx.mock
def test_model_is_downloaded_once_and_unpacked(tmp_path):
    route = respx.get("https://models/x.tar.bz2").mock(
        return_value=httpx.Response(200, content=_archive("x/model.onnx", b"weights"))
    )
    model = ModelFile(
        "x.onnx", "https://models/x.tar.bz2", hashlib.sha256(b"weights").hexdigest(), "x/model.onnx"
    )
    assert fetch_model(model, tmp_path).read_bytes() == b"weights"
    fetch_model(model, tmp_path)
    assert route.call_count == 1


@respx.mock
def test_a_changed_download_is_refused_and_not_kept(tmp_path):
    respx.get("https://models/x.onnx").mock(return_value=httpx.Response(200, content=b"other"))
    model = ModelFile("x.onnx", "https://models/x.onnx", hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(SpeakerError, match="checksum"):
        fetch_model(model, tmp_path)
    assert list(tmp_path.iterdir()) == []


def _voice(angle):
    return [np.cos(angle), np.sin(angle), 0.0]


def test_similar_voices_are_split_despite_one_odd_stretch():
    # Two close voices, and one stretch of the first with a noise in it.
    prints = np.array([_voice(0.0), _voice(1.0), _voice(0.05), _voice(1.05), _voice(-0.7)])
    groups = split_voices(prints, np.array([5.0, 5.0, 5.0, 5.0, 1.2]))
    assert groups[0] == groups[2] == groups[4]
    assert groups[1] == groups[3] != groups[0]


def test_short_stretches_do_not_decide_the_voices():
    prints = np.array([_voice(0.0), _voice(1.0), _voice(2.5), _voice(0.05)])
    groups = split_voices(prints, np.array([5.0, 5.0, 0.3, 5.0]))
    assert groups[0] == groups[3] != groups[1]


def test_too_little_clear_speech_is_one_voice():
    assert split_voices(np.array([_voice(0), _voice(1)]), np.array([5.0, 0.4])) == [0, 0]


def test_one_person_is_not_split_in_two():
    prints = np.array([_voice(0.0), _voice(0.3), _voice(0.1), _voice(0.25)])
    assert split_voices(prints, np.full(4, 5.0)) == [0, 0, 0, 0]


@respx.mock
def test_model_another_process_downloaded_meanwhile_is_used(tmp_path, monkeypatch):
    respx.get("https://models/x.onnx").mock(return_value=httpx.Response(200, content=b"weights"))
    model = ModelFile("x.onnx", "https://models/x.onnx", hashlib.sha256(b"weights").hexdigest())

    def taken(source, target):
        Path(target).write_bytes(b"weights")
        raise PermissionError("in use")

    monkeypatch.setattr("sales_call_analysis.speakers.os.replace", taken)
    assert fetch_model(model, tmp_path).read_bytes() == b"weights"
