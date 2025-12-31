"""FastAPI entrypoint for the Voice Agent.

Flow:
- Receive WAV audio via POST /voice
- Speech-to-text (Deepgram)
- Open conversation fallback (DeepSeek Chat)
- Text-to-speech (Deepgram)
- Return WAV audio
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from contextlib import asynccontextmanager
import uuid
from typing import AsyncIterator
from urllib.parse import quote

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config.settings import Settings
from app.llm.deepseek_client import DeepSeekClient
from app.orchestrator.dialog_manager import DialogManager
from app.stt.deepgram_stt import DeepgramSTT
from app.tts.deepgram_tts import DeepgramTTS
from app.utils.logger import get_logger

logger = get_logger(__name__)


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")


def _strip_markdown_for_tts(text: str) -> str:
    t = text or ""

    # Links/images
    t = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", r"\1", t)
    t = _MD_LINK_RE.sub(r"\1", t)

    # Code markers
    t = t.replace("```", "")
    t = t.replace("`", "")

    # Emphasis markers
    t = t.replace("**", "")
    t = t.replace("*", "")
    t = t.replace("__", "")
    t = t.replace("_", "")

    # Headings, blockquotes, list markers
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", t)
    t = re.sub(r"(?m)^\s*>\s+", "", t)
    t = re.sub(r"(?m)^\s*[-+*]\s+", "", t)
    t = re.sub(r"(?m)^\s*\d+\.\s+", "", t)

    # Compress excessive whitespace
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


async def _strip_markdown_stream_for_tts(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    pending = ""
    tail_keep = 64

    async for c in chunks:
        pending += str(c)
        if len(pending) <= 256:
            continue

        to_process = pending[:-tail_keep]
        pending = pending[-tail_keep:]
        cleaned = _strip_markdown_for_tts(to_process)
        if cleaned:
            yield cleaned

    cleaned = _strip_markdown_for_tts(pending)
    if cleaned:
        yield cleaned


class _TextBroadcast:
    def __init__(self) -> None:
        self._buffer: list[str] = []
        self._subscribers: set[asyncio.Queue[str | None]] = set()
        self._done = False

    def publish(self, chunk: str) -> None:
        if self._done:
            return
        self._buffer.append(chunk)
        for q in list(self._subscribers):
            try:
                q.put_nowait(chunk)
            except Exception:
                pass

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        for q in list(self._subscribers):
            try:
                q.put_nowait(None)
            except Exception:
                pass

    def subscribe(self) -> tuple[list[str], asyncio.Queue[str | None]]:
        q: asyncio.Queue[str | None] = asyncio.Queue()
        self._subscribers.add(q)
        return (list(self._buffer), q)

    def unsubscribe(self, q: asyncio.Queue[str | None]) -> None:
        self._subscribers.discard(q)

    @property
    def done(self) -> bool:
        return self._done


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()

    deepgram_stt = DeepgramSTT(
        api_key=settings.DEEPGRAM_API_KEY,
        model=settings.DEEPGRAM_STT_MODEL,
        language=settings.DEEPGRAM_STT_LANGUAGE,
        smart_format=settings.DEEPGRAM_STT_SMART_FORMAT,
        timeout_s=settings.DEEPGRAM_STT_TIMEOUT_S,
    )

    deepgram_tts = DeepgramTTS(
        api_key=settings.DEEPGRAM_API_KEY,
        model=settings.DEEPGRAM_TTS_MODEL,
        encoding=settings.DEEPGRAM_TTS_ENCODING,
        sample_rate=settings.DEEPGRAM_TTS_SAMPLE_RATE,
        container=settings.DEEPGRAM_TTS_CONTAINER,
        timeout_s=settings.DEEPGRAM_TTS_TIMEOUT_S,
    )
    deepseek_client = DeepSeekClient(
        base_url=settings.DEEPSEEK_BASE_URL,
        api_key=settings.DEEPSEEK_API_KEY,
        model=settings.DEEPSEEK_MODEL,
        timeout_s=settings.DEEPSEEK_TIMEOUT_S,
    )

    logger.info("Python executable: %s", sys.executable)

    logger.info("Deepgram STT model=%s language=%s", settings.DEEPGRAM_STT_MODEL, settings.DEEPGRAM_STT_LANGUAGE)
    logger.info("Deepgram TTS model=%s", settings.DEEPGRAM_TTS_MODEL)

    dialog_manager = DialogManager(
        llm_client=deepseek_client,
    )

    app.state.settings = settings
    app.state.deepseek_client = deepseek_client
    app.state.deepgram_stt = deepgram_stt
    app.state.deepgram_tts = deepgram_tts
    app.state.dialog_manager = dialog_manager
    app.state.text_broadcasts = {}
    app.state.text_broadcasts_lock = asyncio.Lock()

    logger.info("Voice Agent server starting")

    try:
        yield
    finally:
        logger.info("Voice Agent server stopping")
        await deepseek_client.aclose()
        await deepgram_stt.aclose()
        await deepgram_tts.aclose()


app = FastAPI(title="Voice Agent", version="1.0.0", lifespan=lifespan)


def _cors_origins_from_csv(value: str) -> list[str]:
    origins = []
    for part in (value or "").split(","):
        o = part.strip()
        if o:
            origins.append(o)
    return origins


_cors_origins = _cors_origins_from_csv(os.getenv("CORS_ALLOW_ORIGINS", ""))
if not _cors_origins:
    _cors_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-User-Text",
        "X-Assistant-Text",
        "X-Audio-Sample-Rate",
        "X-Audio-Encoding",
        "X-Request-Id",
        "Content-Disposition",
    ],
)


@app.get("/assistant-text/stream/{request_id}")
async def assistant_text_stream(request_id: str):
    async with app.state.text_broadcasts_lock:
        bc: _TextBroadcast | None = app.state.text_broadcasts.get(request_id)

    if bc is None:
        raise HTTPException(status_code=404, detail="Unknown request id")

    buffered, q = bc.subscribe()

    async def event_iter():
        try:
            for c in buffered:
                yield f"data:{c}\n\n"
            while True:
                item = await q.get()
                if item is None:
                    break
                yield f"data:{item}\n\n"
            yield "data:[DONE]\n\n"
        finally:
            bc.unsubscribe(q)
            if bc.done:
                async with app.state.text_broadcasts_lock:
                    app.state.text_broadcasts.pop(request_id, None)

    return StreamingResponse(
        event_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/voice")
async def voice(file: UploadFile = File(...)):
    """Accept WAV audio and return synthesized response audio."""

    settings: Settings = app.state.settings
    stt: DeepgramSTT = app.state.deepgram_stt
    tts: DeepgramTTS = app.state.deepgram_tts
    dialog_manager: DialogManager = app.state.dialog_manager

    wav_bytes = await file.read()
    t0 = time.perf_counter()

    try:
        user_text = await stt.transcribe_wav_bytes(wav_bytes)
        user_text = (user_text or "").strip()

        t_stt = time.perf_counter()

        if not user_text:
            raise HTTPException(status_code=400, detail="Empty transcription")

        logger.info("User said: %s", user_text)

        response_text = await dialog_manager.get_response_text(user_text)
        response_text = (response_text or "").strip()

        t_nlu = time.perf_counter()

        if not response_text:
            raise HTTPException(status_code=502, detail="Empty assistant response")

        logger.info("Assistant response: %s", response_text)

        tts_text = _strip_markdown_for_tts(response_text)
        audio_bytes = await tts.synthesize(tts_text)

        t_tts = time.perf_counter()

        logger.info(
            "Timings: stt=%.2fs nlu/llm=%.2fs tts=%.2fs total=%.2fs",
            t_stt - t0,
            t_nlu - t_stt,
            t_tts - t_nlu,
            t_tts - t0,
        )

        filename = settings.TTS_OUTPUT_FILENAME
        media_type = "audio/wav"

        # Return text as headers so the frontend can render a chat transcript while still
        # receiving raw WAV audio as the response body.
        # Encode as URL-escaped ASCII to keep headers safe.
        headers = {
            "X-User-Text": quote(user_text[:2000]),
            "X-Assistant-Text": quote(response_text[:4000]),
        }

        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={
                **headers,
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/voice failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/voice/stream")
async def voice_stream(file: UploadFile = File(...)):
    stt: DeepgramSTT = app.state.deepgram_stt
    tts: DeepgramTTS = app.state.deepgram_tts
    dialog_manager: DialogManager = app.state.dialog_manager

    wav_bytes = await file.read()
    t0 = time.perf_counter()

    try:
        user_text = await stt.transcribe_wav_bytes(wav_bytes)
        user_text = (user_text or "").strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="Empty transcription")

        t_stt = time.perf_counter()

        request_id = uuid.uuid4().hex
        bc = _TextBroadcast()
        async with app.state.text_broadcasts_lock:
            app.state.text_broadcasts[request_id] = bc

        llm_stream = dialog_manager.get_response_stream(user_text)

        t_first_token: float | None = None
        t_first_audio: float | None = None
        token_chars = 0
        audio_bytes = 0
        logged = False

        def _log_timings() -> None:
            nonlocal logged
            if logged:
                return
            logged = True

            t_end = time.perf_counter()
            first_token_s = (t_first_token - t0) if t_first_token is not None else None
            first_audio_s = (t_first_audio - t0) if t_first_audio is not None else None

            logger.info(
                "Timings (voice/stream): stt=%.2fs first_token=%s first_audio=%s total=%.2fs chars=%d audio_kb=%.1f",
                t_stt - t0,
                f"{first_token_s:.2f}s" if first_token_s is not None else "n/a",
                f"{first_audio_s:.2f}s" if first_audio_s is not None else "n/a",
                t_end - t0,
                token_chars,
                audio_bytes / 1024.0,
            )

        async def llm_stream_tapped():
            async for chunk in llm_stream:
                nonlocal t_first_token, token_chars
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                token_chars += len(str(chunk))
                bc.publish(chunk)
                yield chunk
            bc.finish()

        async def audio_iter():
            try:
                async for audio_chunk in tts.synthesize_stream(
                    _strip_markdown_stream_for_tts(llm_stream_tapped())
                ):
                    nonlocal t_first_audio, audio_bytes
                    if t_first_audio is None:
                        t_first_audio = time.perf_counter()
                    audio_bytes += len(audio_chunk)
                    yield audio_chunk
            except asyncio.CancelledError:
                return
            finally:
                bc.finish()
                _log_timings()

        headers = {
            "X-User-Text": quote(user_text[:2000]),
            "X-Audio-Sample-Rate": str(int(tts.sample_rate)),
            "X-Audio-Encoding": str(tts.encoding),
            "X-Request-Id": request_id,
        }

        return StreamingResponse(
            audio_iter(),
            media_type="application/octet-stream",
            headers=headers,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/voice/stream failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """Accept WAV audio and return transcription as JSON."""

    stt: DeepgramSTT = app.state.deepgram_stt
    wav_bytes = await file.read()
    t0 = time.perf_counter()

    user_text = await stt.transcribe_wav_bytes(wav_bytes)
    user_text = (user_text or "").strip()
    logger.info("Transcribe timing: %.2fs", time.perf_counter() - t0)

    if not user_text:
        raise HTTPException(status_code=400, detail="Empty transcription")

    return {"text": user_text}


@app.post("/chat")
async def chat(text: str = Body(..., embed=True)):
    """Accept text and return synthesized response audio (used for typed or edited messages)."""

    settings: Settings = app.state.settings
    tts: DeepgramTTS = app.state.deepgram_tts
    dialog_manager: DialogManager = app.state.dialog_manager

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty message")

    t0 = time.perf_counter()
    response_text = await dialog_manager.get_response_text(user_text)
    response_text = (response_text or "").strip()
    t_nlu = time.perf_counter()

    if not response_text:
        raise HTTPException(status_code=502, detail="Empty assistant response")

    tts_text = _strip_markdown_for_tts(response_text)
    audio_bytes = await tts.synthesize(tts_text)
    t_tts = time.perf_counter()

    logger.info(
        "Timings (chat): nlu/llm=%.2fs tts=%.2fs total=%.2fs",
        t_nlu - t0,
        t_tts - t_nlu,
        t_tts - t0,
    )

    headers = {
        "X-User-Text": quote(user_text[:2000]),
        "X-Assistant-Text": quote(response_text[:4000]),
    }

    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={
            **headers,
            "Content-Disposition": f'attachment; filename="{settings.TTS_OUTPUT_FILENAME}"',
        },
    )


@app.post("/chat/stream")
async def chat_stream(text: str = Body(..., embed=True)):
    tts: DeepgramTTS = app.state.deepgram_tts
    dialog_manager: DialogManager = app.state.dialog_manager

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty message")

    t0 = time.perf_counter()

    request_id = uuid.uuid4().hex
    bc = _TextBroadcast()
    async with app.state.text_broadcasts_lock:
        app.state.text_broadcasts[request_id] = bc

    llm_stream = dialog_manager.get_response_stream(user_text)

    t_first_token: float | None = None
    t_first_audio: float | None = None
    token_chars = 0
    audio_bytes = 0
    logged = False

    def _log_timings() -> None:
        nonlocal logged
        if logged:
            return
        logged = True

        t_end = time.perf_counter()
        first_token_s = (t_first_token - t0) if t_first_token is not None else None
        first_audio_s = (t_first_audio - t0) if t_first_audio is not None else None

        logger.info(
            "Timings (chat/stream): first_token=%s first_audio=%s total=%.2fs chars=%d audio_kb=%.1f",
            f"{first_token_s:.2f}s" if first_token_s is not None else "n/a",
            f"{first_audio_s:.2f}s" if first_audio_s is not None else "n/a",
            t_end - t0,
            token_chars,
            audio_bytes / 1024.0,
        )

    async def llm_stream_tapped():
        async for chunk in llm_stream:
            nonlocal t_first_token, token_chars
            if t_first_token is None:
                t_first_token = time.perf_counter()
            token_chars += len(str(chunk))
            bc.publish(chunk)
            yield chunk
        bc.finish()

    async def audio_iter():
        try:
            async for audio_chunk in tts.synthesize_stream(
                _strip_markdown_stream_for_tts(llm_stream_tapped())
            ):
                nonlocal t_first_audio, audio_bytes
                if t_first_audio is None:
                    t_first_audio = time.perf_counter()
                audio_bytes += len(audio_chunk)
                yield audio_chunk
        except asyncio.CancelledError:
            return
        finally:
            bc.finish()
            _log_timings()

    headers = {
        "X-User-Text": quote(user_text[:2000]),
        "X-Audio-Sample-Rate": str(int(tts.sample_rate)),
        "X-Audio-Encoding": str(tts.encoding),
        "X-Request-Id": request_id,
    }

    return StreamingResponse(
        audio_iter(),
        media_type="application/octet-stream",
        headers=headers,
    )
