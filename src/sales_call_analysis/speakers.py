"""Who said what: splits a call into two voices and names them Rep and Customer.

The voices are told apart on this PC with sherpa-onnx (the pyannote
segmentation model plus a voice-fingerprint model, on the CPU). That only gives
"voice 1" and "voice 2", so the language model then says which one is the rep.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tarfile
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from .analyze import AnalysisError
from .models import SpokenTurn, Transcript, Word

log = logging.getLogger(__name__)

# With less speech than this there is nothing to tell apart.
MIN_WORDS = 15

# Shorter stretches of speech ("yeah", "okay") have unreliable fingerprints:
# they are sorted once the two voices are known, not used to find them.
_CLEAR_SECONDS = 1.0
# Two groups at least this alike are one person. In tests on real voices, two
# people with similar voices were at most 0.62 alike. One person split in two
# gave 0.78-0.88 three times and 0.59 once, so this catches most, not all.
_SAME_VOICE = 0.7

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_SEGMENTATION_MEMBER = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str  # of the model itself, after unpacking
    member: str | None = None  # its path inside a .tar.bz2


SEGMENTATION = ModelFile(
    "pyannote-segmentation-3-0.onnx",
    f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    _SEGMENTATION_MEMBER,
)
VOICES = ModelFile(
    "campplus_sv_en_voxceleb_16k.onnx",
    f"{_RELEASES}/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
)


class SpeakerError(Exception):
    pass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: int


@dataclass(frozen=True)
class Turn:
    speaker: int
    text: str
    start: float = field(default=0.0, compare=False)


class Diarizer(Protocol):
    def segments(self, path: Path) -> list[Segment]: ...


class WordTranscriber(Protocol):
    def transcribe(self, path: Path) -> Transcript: ...


class RepFinder(Protocol):
    def find_rep(self, transcript: str) -> int: ...


def fetch_model(model: ModelFile, folder: Path) -> Path:
    """The model's path, downloading it the first time. The checksum is
    checked before the file gets its final name."""
    path = folder / model.name
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", model.name)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        download = Path(tmp) / "download"
        with (
            httpx.stream("GET", model.url, follow_redirects=True, timeout=60) as response,
            download.open("wb") as out,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes():
                out.write(chunk)
        if model.member is None:
            data = download.read_bytes()
        else:
            with tarfile.open(download, "r:bz2") as archive:
                member = archive.extractfile(model.member)
                if member is None:
                    raise SpeakerError(f"{model.url} has no {model.member}")
                data = member.read()
        if hashlib.sha256(data).hexdigest() != model.sha256:
            raise SpeakerError(f"{model.name}: the download's checksum is wrong")
        ready = Path(tmp) / model.name
        ready.write_bytes(data)
        try:
            os.replace(ready, path)
        except PermissionError:
            # Windows: another process put it there first and has it open.
            if not path.exists():
                raise
    return path


def split_voices(prints: NDArray[np.float64], seconds: NDArray[np.float64]) -> list[int]:
    """Sort voice fingerprints (unit vectors, one per stretch of speech) into
    two voices, numbered 0 and 1, or all into 0 if they sound like one person.

    Two-means on the angle between fingerprints, weighted by length and started
    from every stretch paired with the one least like it. The library's own
    grouping tends to put one odd stretch in a group by itself and everything
    else in the other when the two voices are alike.
    """
    clear = seconds >= _CLEAR_SECONDS
    if clear.sum() < 2:
        return [0] * len(prints)
    voices, weights = prints[clear], seconds[clear, None]
    likeness = voices @ voices.T
    best_score, best_centers = -np.inf, None
    for first in range(len(voices)):
        centers = voices[[first, int(likeness[first].argmin())]]
        for _ in range(20):
            group = (voices @ centers.T).argmax(axis=1)
            if len(set(group.tolist())) < 2:
                break
            sums = np.stack([(voices * weights)[group == g].sum(axis=0) for g in (0, 1)])
            centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        else:
            score = float(((voices @ centers.T).max(axis=1) * weights[:, 0]).sum())
            if score > best_score:
                best_score, best_centers = score, centers
    if best_centers is None or float(best_centers[0] @ best_centers[1]) >= _SAME_VOICE:
        return [0] * len(prints)
    return [int(g) for g in (prints @ best_centers.T).argmax(axis=1)]


class SherpaDiarizer:
    """Looks for at most two voices: a sales call is a rep and a customer. A
    third person on the line ends up under whichever of the two is closer."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        self._model_dir = model_dir
        self._threads = threads
        self._engines: tuple[Any, Any] | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._engines is None:
            segmentation = fetch_model(SEGMENTATION, self._model_dir)
            voices = fetch_model(VOICES, self._model_dir)
            import sherpa_onnx as so

            voice_config = so.SpeakerEmbeddingExtractorConfig(
                model=str(voices), num_threads=self._threads
            )
            config = so.OfflineSpeakerDiarizationConfig(
                segmentation=so.OfflineSpeakerSegmentationModelConfig(
                    pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(segmentation)
                    ),
                    num_threads=self._threads,
                ),
                embedding=voice_config,
                # A low threshold cuts at every possible change of voice;
                # split_voices then sorts the pieces.
                clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.3),
                min_duration_on=0.2,
                min_duration_off=0.3,
            )
            if not config.validate():
                raise SpeakerError("the speaker models could not be loaded")
            self._engines = (
                so.OfflineSpeakerDiarization(config),
                so.SpeakerEmbeddingExtractor(voice_config),
            )
        return self._engines

    def segments(self, path: Path) -> list[Segment]:
        from faster_whisper.audio import decode_audio

        cutter, extractor = self._load()
        rate = cutter.sample_rate
        audio = decode_audio(str(path), sampling_rate=rate)
        pieces, prints = [], []
        for piece in cutter.process(audio).sort_by_start_time():
            stream = extractor.create_stream()
            stream.accept_waveform(rate, audio[int(piece.start * rate) : int(piece.end * rate)])
            stream.input_finished()
            if not extractor.is_ready(stream):  # too short to fingerprint
                continue
            print_ = np.array(extractor.compute(stream), dtype=np.float64)
            pieces.append(piece)
            prints.append(print_ / np.linalg.norm(print_))
        if not pieces:
            return []
        seconds = np.array([p.end - p.start for p in pieces])
        groups = split_voices(np.stack(prints), seconds)
        return [Segment(p.start, p.end, g) for p, g in zip(pieces, groups, strict=True)]


def to_turns(words: Sequence[Word], segments: Sequence[Segment]) -> list[Turn]:
    """Give each word to the voice that overlaps it most (or is nearest, if
    none does) and join neighbouring words of the same voice."""
    if not segments:
        return []

    def voice(word: Word) -> int:
        def closeness(s: Segment) -> tuple[float, float]:
            overlap = min(word.end, s.end) - max(word.start, s.start)
            # Negative overlap is the gap to the segment, so nearest wins.
            return overlap, -s.start

        return max(segments, key=closeness).speaker

    turns: list[tuple[int, float, list[str]]] = []
    for word in words:
        speaker = voice(word)
        if turns and turns[-1][0] == speaker:
            turns[-1][2].append(word.text)
        else:
            turns.append((speaker, word.start, [word.text]))
    joined = (Turn(speaker, " ".join("".join(parts).split()), at) for speaker, at, parts in turns)
    return [turn for turn in joined if turn.text]


def render(turns: Sequence[Turn], names: Callable[[int], str]) -> str:
    return "\n".join(f"{names(turn.speaker)}: {turn.text}" for turn in turns)


class LabellingTranscriber:
    """Wraps a transcriber so its text reads `Rep: ...` / `Customer: ...`.

    Labels are a bonus: if the voices can't be told apart, the plain
    transcript is returned, as without this step. A language model that can't
    be reached is not caught, because the analysis needs it too and the call is
    retried later."""

    def __init__(
        self, transcriber: WordTranscriber, diarizer: Diarizer, rep_finder: RepFinder
    ) -> None:
        self._transcriber = transcriber
        self._diarizer = diarizer
        self._rep_finder = rep_finder

    def transcribe(self, path: Path) -> Transcript:
        transcript = self._transcriber.transcribe(path)
        if transcript.word_count < MIN_WORDS:
            return transcript
        try:
            turns = to_turns(transcript.words, self._diarizer.segments(path))
        except Exception:
            log.exception("telling the speakers apart failed; using the plain transcript")
            return transcript
        voices = sorted({turn.speaker for turn in turns})
        if len(voices) != 2:
            log.info("heard %d voices; using the plain transcript", len(voices))
            return transcript
        try:
            rep = voices[self._rep_finder.find_rep(render(turns, _numbered(voices))) - 1]
        except AnalysisError as exc:
            log.warning("%s; using the plain transcript", exc)
            return transcript

        def name(speaker: int) -> str:
            return "Rep" if speaker == rep else "Customer"

        return replace(
            transcript,
            text=render(turns, name),
            turns=tuple(SpokenTurn(name(turn.speaker), turn.text, turn.start) for turn in turns),
        )


def _numbered(voices: Sequence[int]) -> Callable[[int], str]:
    return lambda speaker: f"Speaker {voices.index(speaker) + 1}"
