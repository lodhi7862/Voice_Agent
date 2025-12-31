"""Dialog manager."""

from __future__ import annotations

from typing import AsyncIterator

from app.llm.deepseek_client import DeepSeekClient, DeepSeekMessage
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DialogManager:
    def __init__(
        self,
        llm_client: DeepSeekClient,
    ) -> None:
        self._llm = llm_client

    async def get_response_text(self, user_text: str) -> str:
        """Return assistant response text for the given user text."""

        return await self._llm_response(user_text)

    def get_response_stream(self, user_text: str) -> AsyncIterator[str]:
        system_prompt = (
            "You are a helpful voice assistant. "
            "Always respond in English only. "
            "If the user message contains other languages or mixed characters, still reply in English. "
            "Answer fact questions directly (e.g., capitals, definitions) with the correct answer first. "
            "Keep responses concise and spoken-language friendly. "
            "Avoid markdown and avoid long lists unless asked."
        )

        messages = [
            DeepSeekMessage(role="system", content=system_prompt),
            DeepSeekMessage(role="user", content=user_text),
        ]

        return self._llm.chat_stream(messages, temperature=0.2, max_tokens=180)

    async def _llm_response(self, user_text: str) -> str:
        """LLM fallback with a simple, reusable prompt format."""

        system_prompt = (
            "You are a helpful voice assistant. "
            "Always respond in English only. "
            "If the user message contains other languages or mixed characters, still reply in English. "
            "Answer fact questions directly (e.g., capitals, definitions) with the correct answer first. "
            "Keep responses concise and spoken-language friendly. "
            "Avoid markdown and avoid long lists unless asked."
        )

        messages = [
            DeepSeekMessage(role="system", content=system_prompt),
            DeepSeekMessage(role="user", content=user_text),
        ]

        return await self._llm.chat(messages, temperature=0.2, max_tokens=180)
