# Voice Agent Frontend

## Dev setup

From this folder:

```bash
npm install
npm run dev
```

## Configure backend URL

Optionally create a `.env` file in this folder:

```
VITE_API_BASE_URL=http://localhost:8000
```

The FastAPI backend must allow CORS from `http://localhost:5173`.
