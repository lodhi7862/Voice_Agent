"""Audio utilities.

The API accepts WAV input; we do lightweight validation and store it as a temp file.
"""

from __future__ import annotations

import os
import tempfile

from fastapi import HTTPException, UploadFile


async def safe_wav_upload_to_tempfile(upload: UploadFile) -> str:
    """Persist an uploaded WAV file to a temp location and return the file path."""

    filename = (upload.filename or "").lower()
    content_type = (upload.content_type or "").lower()

    if not (filename.endswith(".wav") or content_type in {"audio/wav", "audio/x-wav", "audio/wave"}):
        raise HTTPException(status_code=400, detail="Only WAV audio is supported")

    fd, path = tempfile.mkstemp(prefix="voice_in_", suffix=".wav")
    os.close(fd)

    with open(path, "wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    return path
