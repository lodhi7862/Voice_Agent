# Voice Agent (FastAPI + Deepgram STT + DeepSeek + Deepgram Streaming TTS)

Real-time **voice assistant** with:

- **Deepgram STT** (speech → text)
- **DeepSeek LLM** (token streaming)
- **Deepgram Streaming TTS** (WebSocket, audio streamed while tokens arrive)
- **React UI** (live audio playback + live assistant text)

The assistant response is produced in **Markdown** (rendered in the UI), and the backend strips Markdown before sending text into TTS.

## 1) Project structure

```
voice_agent/
  app/
    main.py
    config/settings.py
    stt/deepgram_stt.py
    llm/deepseek_client.py
    tts/deepgram_tts.py
    orchestrator/dialog_manager.py
    utils/logger.py
  frontend/
    src/
    package.json
  requirements.txt
  .env.example
  README.md
```

## 2) Prerequisites

- Python 3.10+ recommended
- Node.js 18+ recommended (for the React frontend)
- API keys:
  - Deepgram (`DEEPGRAM_API_KEY`)
  - DeepSeek (`DEEPSEEK_API_KEY`)

## 3) Setup (Backend)

### Create a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
\.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

## 4) Configure environment

Copy `.env.example` to `.env` and fill in your keys:

```text
DEEPGRAM_API_KEY=...
DEEPSEEK_API_KEY=...
```

Important:

- Do **not** commit `.env` (it is ignored by `.gitignore`).

## 5) Run the server

From `voice_agent/`:

```powershell
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend is available at:

- `http://localhost:8000`

## 6) Run the React UI (Frontend)

From `voice_agent/frontend`:

```powershell
npm install
npm run dev
```

Open:

- `http://localhost:5173`

If your backend is not on port 8000, create `voice_agent/frontend/.env`:

```text
VITE_API_BASE_URL=http://localhost:8000
```

## 7) API Endpoints

### Streaming (recommended)

- `POST /voice/stream`
  - form-data: `file` = WAV
  - returns: `application/octet-stream` audio stream (`linear16` PCM)
  - headers:
    - `X-User-Text`
    - `X-Request-Id`
    - `X-Audio-Sample-Rate`
    - `X-Audio-Encoding`

- `POST /chat/stream`
  - json: `{ "text": "..." }`
  - returns: `application/octet-stream` audio stream (`linear16` PCM)
  - headers: same as above

- `GET /assistant-text/stream/{request_id}`
  - returns: `text/event-stream` (SSE)
  - used by the UI to display assistant text incrementally

### Non-streaming

- `POST /voice` (WAV in, WAV out)
- `POST /chat` (text in, WAV out)
- `POST /transcribe` (WAV in, JSON out)

## 8) Notes

- The frontend plays live audio using the WebAudio API.
- Backend logs include timing metrics such as:
  - STT time
  - time-to-first-token
  - time-to-first-audio
  - total
