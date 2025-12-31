"""Piper-based Text-to-Speech.

Piper is typically used as a CLI binary. This module wraps it so the rest of the app
doesn't care whether TTS is local, remote, etc.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PiperTTS:
    piper_bin: str
    model_path: str
    config_path: str | None = None
    speaker: int | None = None
    sample_rate: int = 22050

    def _resolve_piper_executable(self) -> str:
        p = (self.piper_bin or "").strip()
        if not p:
            raise RuntimeError("PIPER_BIN is empty")

        # Absolute or relative path
        if os.path.exists(p):
            return str(Path(p))

        # Resolve from PATH
        resolved = shutil.which(p)
        if resolved:
            return resolved

        raise RuntimeError(
            "Piper executable not found. Set PIPER_BIN to the full path of piper.exe "
            "or add piper to your PATH."
        )

    def synthesize_to_wav(self, text: str) -> str:
        """Synthesize `text` to a temporary WAV file and return its path."""

        if not text.strip():
            raise ValueError("TTS text is empty")

        if not self.model_path:
            raise ValueError("PIPER_MODEL is required")

        model_path = Path(self.model_path)
        if not model_path.exists():
            raise RuntimeError(f"PIPER_MODEL not found: {self.model_path}")

        piper_exe = self._resolve_piper_executable()

        fd, out_path = tempfile.mkstemp(prefix="voice_out_", suffix=".wav")
        os.close(fd)

        cmd = [piper_exe, "--model", str(model_path), "--output_file", out_path]

        if self.config_path:
            cmd.extend(["--config", self.config_path])

        if self.speaker is not None:
            cmd.extend(["--speaker", str(self.speaker)])

        # Piper reads text from stdin
        logger.info("Running Piper TTS: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"Piper failed (code={proc.returncode}): {stderr}")

        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("Piper produced no output WAV")

        return out_path
