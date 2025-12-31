from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass
class DeepgramSTT:
    api_key: str
    model: str = "nova-3"
    language: str = "en"
    smart_format: bool = True
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=self.timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav",
        }

        params = {
            "model": self.model,
            "language": self.language,
            "smart_format": "true" if self.smart_format else "false",
        }

        resp = await self._client.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            headers=headers,
            content=wav_bytes,
        )
        resp.raise_for_status()

        data = resp.json() or {}
        results = (data or {}).get("results") or {}
        channels = results.get("channels") or []
        if not channels:
            return ""

        alternatives = (channels[0] or {}).get("alternatives") or []
        if not alternatives:
            return ""

        transcript = (alternatives[0] or {}).get("transcript")
        return str(transcript or "").strip()
