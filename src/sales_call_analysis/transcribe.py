"""Speech to text with faster-whisper, on the GPU when it works."""

from __future__ import annotations

import glob
import logging
import os
import site
import sys
from pathlib import Path
from typing import Any, Literal

from .models import Transcript

log = logging.getLogger(__name__)

Device = Literal["auto", "cuda", "cpu"]
_dll_dirs_added = False


def _add_cuda_dll_dirs() -> None:
    """CTranslate2 needs cuBLAS and cuDNN; on Windows they come from the
    nvidia-* wheels, whose DLL folders aren't on the search path."""
    global _dll_dirs_added
    if _dll_dirs_added or sys.platform != "win32":
        return
    _dll_dirs_added = True
    for packages in site.getsitepackages():
        for folder in glob.glob(os.path.join(packages, "nvidia", "*", "bin")):
            os.add_dll_directory(folder)
            os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


class Transcriber:
    """Loads the Whisper model on first use and keeps it loaded.

    With device "auto" it tries CUDA first. A CUDA failure (missing cuBLAS or
    cuDNN DLLs, out of GPU memory) can surface at load time or only once
    decoding starts, so a failed transcription is retried once on the CPU and
    the CPU is used from then on.
    """

    def __init__(self, model_size: str = "small", device: Device = "auto") -> None:
        self._model_size = model_size
        self._device: Literal["cuda", "cpu"] = "cpu" if device == "cpu" else "cuda"
        self._may_fall_back = device == "auto"
        self._model: Any = None

    @property
    def device(self) -> str:
        return self._device

    def _load(self) -> Any:
        if self._model is None:
            if self._device == "cuda":
                _add_cuda_dll_dirs()
            from faster_whisper import WhisperModel

            compute_type = "float16" if self._device == "cuda" else "int8"
            log.info("loading whisper %s on %s (%s)", self._model_size, self._device, compute_type)
            self._model = WhisperModel(
                self._model_size, device=self._device, compute_type=compute_type
            )
        return self._model

    def _run(self, path: Path) -> Transcript:
        segments, info = self._load().transcribe(str(path), vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return Transcript(text=text, language=info.language, duration_seconds=info.duration)

    def transcribe(self, path: Path) -> Transcript:
        try:
            return self._run(path)
        except (RuntimeError, OSError) as exc:
            if not (self._may_fall_back and self._device == "cuda"):
                raise
            log.warning("whisper on CUDA failed (%s); using the CPU from now on", exc)
            self._device = "cpu"
            self._model = None
            return self._run(path)
