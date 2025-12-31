"""Rasa REST client.

We use two endpoints:
- POST /model/parse for intent classification
- POST /webhooks/rest/webhook to get a text response from Rasa rules/stories
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RasaParseResult:
    intent_name: str
    confidence: float


class RasaClient:
    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def parse(self, text: str) -> RasaParseResult:
        url = f"{self._base_url}/model/parse"
        payload = {"text": text}

        resp = await self._client.post(url, json=payload)
        resp.raise_for_status()

        data = resp.json()
        intent = (data or {}).get("intent") or {}

        return RasaParseResult(
            intent_name=intent.get("name", ""),
            confidence=float(intent.get("confidence", 0.0) or 0.0),
        )

    async def get_response_text(self, sender_id: str, text: str) -> str:
        """Ask Rasa to generate a response based on its rules/stories."""

        url = f"{self._base_url}/webhooks/rest/webhook"
        payload = {"sender": sender_id, "message": text}

        resp = await self._client.post(url, json=payload)
        resp.raise_for_status()

        data = resp.json()
        if not isinstance(data, list) or not data:
            return ""

        # Rasa returns a list of message dicts: {"recipient_id":..., "text":...}
        for item in data:
            if isinstance(item, dict) and item.get("text"):
                return str(item["text"])

        return ""
