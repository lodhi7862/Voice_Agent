"""App settings loaded from environment variables.

This keeps secrets and deployment-specific values out of the code.
"""

from __future__ import annotations

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Environment-driven settings."""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    # Server
    LOG_LEVEL: str = "INFO"

    # CORS
    CORS_ALLOW_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Deepgram
    DEEPGRAM_API_KEY: str = Field(..., env=("DEEPGRAM_API_KEY", "deepgram_api"))
    DEEPGRAM_STT_MODEL: str = "nova-3"
    DEEPGRAM_STT_LANGUAGE: str = "en"
    DEEPGRAM_STT_SMART_FORMAT: bool = True
    DEEPGRAM_STT_TIMEOUT_S: float = 30.0
    DEEPGRAM_TTS_MODEL: str = "aura-asteria-en"
    DEEPGRAM_TTS_ENCODING: str = "linear16"
    DEEPGRAM_TTS_SAMPLE_RATE: int = 16000
    DEEPGRAM_TTS_CONTAINER: str = "wav"
    DEEPGRAM_TTS_TIMEOUT_S: float = 10.0

    # DeepSeek
    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-chat"
    DEEPSEEK_TIMEOUT_S: float = 30.0

    # API
    TTS_OUTPUT_FILENAME: str = "response.wav"
