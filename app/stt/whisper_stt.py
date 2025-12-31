"""Whisper-based Speech-to-Text.

This implementation uses the open-source `openai-whisper` package.
For CPU-only machines, choose a smaller model (tiny/base) in `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
from dataclasses import field
import subprocess
import numpy as np

import whisper
import whisper.audio

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WhisperSTT:
    """Loads a Whisper model and provides transcription."""

    model_name: str = "base"
    language: str | None = None
    _ffmpeg_verified: bool = field(default=False, init=False, repr=False)
    _ffmpeg_path: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._ensure_ffmpeg_available()
        self._model = whisper.load_model(self.model_name)

    def _ensure_ffmpeg_available(self) -> None:
        """Ensure Whisper can execute ffmpeg (required for audio decoding).

        On Windows this frequently fails if ffmpeg is not installed system-wide.
        We use `imageio-ffmpeg` to get a bundled binary and point Whisper at it.
        """

        try:
            import imageio_ffmpeg  # type: ignore
        except Exception:
            return

        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return

        if not ffmpeg_exe:
            return

        ffmpeg_path = Path(ffmpeg_exe)
        if not ffmpeg_path.exists():
            return

        self._ffmpeg_path = str(ffmpeg_path)

        # Put ffmpeg directory first in PATH so subprocess can resolve it.
        ffmpeg_dir = str(ffmpeg_path.parent)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path

        # Whisper allows overriding the ffmpeg binary used by load_audio.
        os.environ["FFMPEG_BINARY"] = str(ffmpeg_path)
        # Some whisper versions use whisper.audio.FFMPEG_BINARY, others hardcode "ffmpeg".
        # Set it if present, but also patch load_audio below for reliability.
        if hasattr(whisper.audio, "FFMPEG_BINARY"):
            whisper.audio.FFMPEG_BINARY = str(ffmpeg_path)

        # Patch whisper's audio loader to call our bundled ffmpeg exe.
        # In this installed whisper version, whisper/audio.py hardcodes cmd[0] = "ffmpeg",
        # which fails on Windows because the bundled binary isn't named ffmpeg.exe.
        def _load_audio_with_bundled_ffmpeg(file: str, sr: int = whisper.audio.SAMPLE_RATE):
            cmd = [
                str(ffmpeg_path),
                "-nostdin",
                "-threads",
                "0",
                "-i",
                file,
                "-f",
                "s16le",
                "-ac",
                "1",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-",
            ]
            try:
                out = subprocess.run(cmd, capture_output=True, check=True).stdout
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"Failed to load audio: {e.stderr.decode(errors='ignore')}"
                ) from e
            return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

        whisper.audio.load_audio = _load_audio_with_bundled_ffmpeg

        logger.info("Whisper ffmpeg configured: %s", self._ffmpeg_path)

    def transcribe_file(self, wav_path: str) -> str:
        """Transcribe the WAV file to text."""

        # Re-assert ffmpeg availability at call time (important for long-running servers
        # or if environment changes between startup and the request).
        self._ensure_ffmpeg_available()

        if not self._ffmpeg_verified:
            if not self._ffmpeg_path:
                raise RuntimeError("Whisper ffmpeg path is not set")
            try:
                subprocess.run(
                    [self._ffmpeg_path, "-version"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Whisper ffmpeg not found: {self._ffmpeg_path}"
                ) from exc
            self._ffmpeg_verified = True

        result = self._model.transcribe(
            wav_path,
            language=self.language,
            fp16=False,
        )
        return (result or {}).get("text", "")
