"""DeepSeek Chat API client.

This module is intentionally small and isolated so you can swap LLM providers later.

DeepSeek provides an OpenAI-compatible Chat Completions API.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import AsyncIterator

import httpx

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DeepSeekMessage:
    role: str
    content: str


class DeepSeekClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: list[DeepSeekMessage],
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        """Call DeepSeek Chat Completions and return assistant text."""

        url = f"{self._base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }

        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

        resp = await self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()

        data = resp.json() or {}
        choices = data.get("choices") or []
        if not choices:
            return ""

        message = (choices[0] or {}).get("message") or {}
        return str(message.get("content") or "")

    async def chat_stream(
        self,
        messages: list[DeepSeekMessage],
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        url = f"{self._base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }

        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

        async with self._client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()

            async for line in resp.aiter_lines():
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[len("data:") :].strip()
                if not line or line == "[DONE]":
                    if line == "[DONE]":
                        break
                    continue

                try:
                    data = json.loads(line)
                except Exception:
                    continue

                choices = data.get("choices") or []
                if not choices:
                    continue

                delta = (choices[0] or {}).get("delta") or {}
                chunk = delta.get("content")
                if chunk:
                    yield str(chunk)
