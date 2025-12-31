# Voice Agent (FastAPI + Whisper + Rasa NLU + DeepSeek + Piper)

A clean, modular, CPU-friendly **Voice Chatbot** project:

- Microphone audio (client) → `POST /voice` (server)
- **Whisper STT**: speech → text
- **Rasa NLU**: intent classification + rule responses
- **DeepSeek Chat**: open conversation fallback
- **Piper TTS**: text → speech (WAV)

## 1) Project structure

```
voice_agent/
  app/
    main.py
    config/settings.py
    stt/whisper_stt.py
    nlu/rasa_client.py
    nlu/intents.py
    llm/deepseek_client.py
    tts/piper_tts.py
    orchestrator/dialog_manager.py
    utils/audio.py
    utils/logger.py
  rasa/
    data/nlu.yml
    data/rules.yml
    domain.yml
    config.yml
  scripts/
    start_rasa.sh
    start_server.sh
  requirements.txt
  .env
  README.md
```

## 2) Prerequisites

- **Python 3.10 (64-bit)** recommended.
- On Windows, Rasa does not install cleanly on Python 3.12/3.13, so use Python 3.10 for this project.
- This project pins FastAPI to a version that works with **Pydantic v1**, because Rasa 3.6.x depends on Pydantic v1.
- CPU-only environment (works on Core i5 / 16GB RAM)
- A DeepSeek API key
- Piper installed (binary) and a Piper voice model (`.onnx`)

## 3) Setup

### Create a virtual environment

Windows PowerShell:

```
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```
pip install -r requirements.txt
```

This installs both:

- FastAPI voice server dependencies
- Rasa (to run the NLU REST service)

## 4) Configure environment

Edit `.env` and set:

- `DEEPSEEK_API_KEY`
- `PIPER_BIN` (path or `piper`)
- `PIPER_MODEL` (path to `.onnx`)
- optionally `PIPER_CONFIG`

## 5) Run Rasa (NLU service)

From `voice_agent/`:

Use the same `.venv` (Python 3.10) where you installed `requirements.txt`.

### Option A: bash script (Git Bash / WSL)

```
bash scripts/start_rasa.sh
```

### Option B: manual (works anywhere)

```
rasa train --domain rasa/domain.yml --data rasa/data --config rasa/config.yml --out rasa/models
rasa run --enable-api --cors "*" --port 5005 --model rasa/models
```

Verify:

- `http://localhost:5005/version`

## 6) Run the FastAPI server

From `voice_agent/`:

### Option A: bash script

```
bash scripts/start_server.sh
```

### Option B: manual

```
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 6.1) Run the React UI (frontend)

The frontend lives in `voice_agent/frontend`.

From `voice_agent/frontend`:

```bash
npm install
npm run dev
```

Open:

- `http://localhost:5173`

The UI records your microphone, sends it to `POST http://localhost:8000/voice`, and plays back the returned WAV.

If your backend is not on port 8000, create `voice_agent/frontend/.env`:

```
VITE_API_BASE_URL=http://localhost:8000
```

## 7) Call the API

### Request

`POST http://localhost:8000/voice`

Form-data:
- `file`: a `.wav` file

### Example (curl)

```
curl -X POST "http://localhost:8000/voice" \
  -F "file=@your_audio.wav" \
  --output response.wav
```

## 8) Routing logic (Rasa vs DeepSeek)

- Every request first calls `POST /model/parse` on Rasa.
- If intent is one of the fixed intents in `app/nlu/intents.py` **and** confidence ≥ `NLU_CONFIDENCE_THRESHOLD`, we ask Rasa for the response via `/webhooks/rest/webhook`.
- Otherwise we call DeepSeek Chat.

## 9) Example DeepSeek prompt format

Implemented in `app/orchestrator/dialog_manager.py`:

- `system`: "You are a helpful voice assistant..."
- `user`: the transcribed text

You can extend this to include conversation history later.
