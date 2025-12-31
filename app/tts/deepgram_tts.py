from __future__ import annotations

from dataclasses import dataclass

import httpx
import asyncio
import json
import time
from typing import AsyncIterator

import websockets


@dataclass
class DeepgramTTS:
    api_key: str
    model: str = "aura-2-thalia-en"
    encoding: str = "linear16"
    sample_rate: int = 24000
    container: str = "wav"
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=self.timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def synthesize(self, text: str) -> bytes:
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }

        params = {
            "model": self.model,
            "encoding": self.encoding,
            "sample_rate": str(int(self.sample_rate)),
            "container": self.container,
        }

        resp = await self._client.post(
            "https://api.deepgram.com/v1/speak",
            params=params,
            headers=headers,
            json={"text": text},
        )
        resp.raise_for_status()
        return resp.content

    async def synthesize_stream(self, text_stream: AsyncIterator[str]) -> AsyncIterator[bytes]:
        headers = {
            "Authorization": f"Token {self.api_key}",
        }

        qs = {
            "model": self.model,
            "encoding": self.encoding,
            "sample_rate": str(int(self.sample_rate)),
        }

        ws_url = "wss://api.deepgram.com/v1/speak?" + "&".join(f"{k}={v}" for k, v in qs.items())

        q: asyncio.Queue[bytes | None] = asyncio.Queue()
        flushed = asyncio.Event()

        async def _recv_loop(ws) -> None:
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        await q.put(bytes(msg))
                        continue

                    try:
                        data = json.loads(str(msg))
                    except Exception:
                        continue

                    if (data or {}).get("type") == "Flushed":
                        flushed.set()
            finally:
                await q.put(None)

        connect_kwargs = {
            "ping_interval": 20,
            "ping_timeout": 20,
            "close_timeout": 5,
        }

        try:
            ws_cm = websockets.connect(ws_url, extra_headers=headers, **connect_kwargs)
        except TypeError:
            ws_cm = websockets.connect(ws_url, additional_headers=headers, **connect_kwargs)

        async with ws_cm as ws:
            recv_task = asyncio.create_task(_recv_loop(ws))
            try:
                buf = ""
                last_flush = 0.0

                async def _send_speak(text: str, do_flush: bool) -> None:
                    nonlocal last_flush
                    if not text:
                        return
                    await ws.send(json.dumps({"type": "Speak", "text": text}))
                    if do_flush:
                        await ws.send(json.dumps({"type": "Flush"}))
                        last_flush = time.monotonic()

                async for chunk in text_stream:
                    if not chunk:
                        continue

                    buf += str(chunk)

                    should_flush = False
                    if any(buf.endswith(p) for p in (".", "?", "!", "\n")):
                        should_flush = True

                    now = time.monotonic()
                    if len(buf) >= 80:
                        should_flush = True
                    if buf and (now - last_flush) >= 0.35:
                        should_flush = True

                    if should_flush:
                        await _send_speak(buf, do_flush=True)
                        buf = ""

                    while True:
                        item = q.get_nowait() if not q.empty() else None
                        if item is None:
                            break
                        yield item

                if buf:
                    await _send_speak(buf, do_flush=True)

                await ws.send(json.dumps({"type": "Flush"}))
                await flushed.wait()
                await ws.send(json.dumps({"type": "Close"}))

                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            finally:
                recv_task.cancel()
