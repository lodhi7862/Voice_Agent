import { useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { Mic, Square, Sparkles, Volume2, UploadCloud } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { blobToWav } from './utils/wav.js'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i))
  }
}

function pcm16ChunksToWavBlob(chunks, sampleRate) {
  const dataSize = chunks.reduce((sum, c) => sum + (c?.byteLength || 0), 0)
  const buffer = new ArrayBuffer(44 + dataSize)
  const view = new DataView(buffer)

  writeAscii(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeAscii(view, 8, 'WAVE')
  writeAscii(view, 12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeAscii(view, 36, 'data')
  view.setUint32(40, dataSize, true)

  const out = new Uint8Array(buffer)
  let off = 44
  for (const c of chunks) {
    if (!c || !c.byteLength) continue
    out.set(c, off)
    off += c.byteLength
  }

  return new Blob([buffer], { type: 'audio/wav' })
}

function pcm16ToFloat32(u8) {
  const len = Math.floor(u8.byteLength / 2)
  const out = new Float32Array(len)
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength)
  for (let i = 0; i < len; i++) {
    out[i] = dv.getInt16(i * 2, true) / 32768
  }
  return out
}

function decodeHeaderValue(v) {
  if (!v) return ''
  try {
    return decodeURIComponent(v)
  } catch {
    return v
  }
}

function makeId() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function') {
    return globalThis.crypto.randomUUID()
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`
}

function formatMs(ms) {
  const total = Math.floor(ms / 1000)
  const m = String(Math.floor(total / 60)).padStart(2, '0')
  const s = String(total % 60).padStart(2, '0')
  return `${m}:${s}`
}

export default function App() {
  const [supported, setSupported] = useState(true)
  const [permissionError, setPermissionError] = useState('')

  const [isRecording, setIsRecording] = useState(false)
  const [isSending, setIsSending] = useState(false)
  const [status, setStatus] = useState('Ready')

  const [sendMode, setSendMode] = useState('auto')
  const [draftText, setDraftText] = useState('')
  const [typedText, setTypedText] = useState('')

  const [elapsedMs, setElapsedMs] = useState(0)
  const startTsRef = useRef(0)
  const intervalRef = useRef(null)

  const [responseUrl, setResponseUrl] = useState('')
  const audioRef = useRef(null)

  const [messages, setMessages] = useState([])
  const chatScrollRef = useRef(null)

  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])

  const [lastWavBytes, setLastWavBytes] = useState(0)

  useEffect(() => {
    if (!chatScrollRef.current) return
    chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight
  }, [messages.length])

  useEffect(() => {
    const ok = !!(navigator.mediaDevices && window.MediaRecorder)
    setSupported(ok)
  }, [])

  useEffect(() => {
    return () => {
      if (intervalRef.current) window.clearInterval(intervalRef.current)
      if (responseUrl) URL.revokeObjectURL(responseUrl)
    }
  }, [responseUrl])

  const subtitle = useMemo(() => {
    if (!supported) return 'Your browser does not support microphone recording.'
    if (permissionError) return permissionError
    return 'Record, send, and listen to the AI response.'
  }, [supported, permissionError])

  async function sendTextToAssistant(text) {
    const userText = (text || '').trim()
    if (!userText) return

    setIsSending(true)
    setStatus('Sending text…')

    try {
      const res = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: userText })
      })

      if (!res.ok) {
        const msg = await res.text()
        throw new Error(msg || `Request failed: ${res.status}`)
      }

      const hdrUser = decodeHeaderValue(res.headers.get('x-user-text'))
      if (hdrUser) {
        setMessages((prev) => {
          const next = [...prev]
          next.push({ id: makeId(), role: 'user', text: hdrUser, ts: Date.now() })
          return next
        })
      }

      const requestId = res.headers.get('x-request-id') || ''
      const assistantMsgId = makeId()
      setMessages((prev) => [...prev, { id: assistantMsgId, role: 'assistant', text: '', ts: Date.now() }])

      const textAbort = new AbortController()
      const textTask = (async () => {
        if (!requestId) return
        const tr = await fetch(`${API_BASE_URL}/assistant-text/stream/${requestId}`, {
          headers: { Accept: 'text/event-stream' },
          signal: textAbort.signal
        })
        if (!tr.ok) return
        const r = tr.body?.getReader?.()
        if (!r) return

        const dec = new TextDecoder()
        let buf = ''
        while (true) {
          const { value, done } = await r.read()
          if (done) break
          buf += dec.decode(value, { stream: true })
          let idx
          while ((idx = buf.indexOf('\n\n')) >= 0) {
            const raw = buf.slice(0, idx)
            buf = buf.slice(idx + 2)
            const line = raw
              .split('\n')
              .map((l) => l.replace(/\r$/, ''))
              .find((l) => l.startsWith('data:'))
            if (!line) continue
            const data = line.slice(5)
            if (data === '[DONE]') return
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, text: (m.text || '') + data } : m))
            )
          }
        }
      })()

      const sampleRate = Number(res.headers.get('x-audio-sample-rate') || 16000)

      const reader = res.body?.getReader?.()
      if (!reader) throw new Error('Streaming not supported by browser')

      const audioCtx = new (window.AudioContext || window.webkitAudioContext)()
      await audioCtx.resume().catch(() => {})
      let nextTime = audioCtx.currentTime + 0.08
      const pcmChunks = []

      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        if (!value || value.byteLength === 0) continue

        const u8 = value instanceof Uint8Array ? value : new Uint8Array(value)
        pcmChunks.push(u8)

        const samples = pcm16ToFloat32(u8)
        if (samples.length) {
          const buf = audioCtx.createBuffer(1, samples.length, sampleRate)
          buf.getChannelData(0).set(samples)
          const src = audioCtx.createBufferSource()
          src.buffer = buf
          src.connect(audioCtx.destination)
          const startAt = Math.max(nextTime, audioCtx.currentTime + 0.02)
          src.start(startAt)
          nextTime = startAt + samples.length / sampleRate
        }
      }

      const outBlob = pcm16ChunksToWavBlob(pcmChunks, sampleRate)
      const url = URL.createObjectURL(outBlob)

      if (responseUrl) URL.revokeObjectURL(responseUrl)
      setResponseUrl(url)
      setStatus('Done. Tap play.')

      textAbort.abort()
      await textTask.catch(() => {})
    } catch (e) {
      setStatus('Error')
      setPermissionError(String(e?.message || e))
      setMessages((prev) => [
        ...prev,
        { id: makeId(), role: 'error', text: String(e?.message || e), ts: Date.now() }
      ])
    } finally {
      setIsSending(false)
    }
  }

  async function startRecording() {
    setPermissionError('')
    setStatus('Requesting microphone…')

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1
        }
      })

      const recorder = new MediaRecorder(stream)
      chunksRef.current = []

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data)
      }

      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
      }

      recorder.start(200)
      mediaRecorderRef.current = recorder
      setIsRecording(true)

      startTsRef.current = Date.now()
      setElapsedMs(0)
      intervalRef.current = window.setInterval(() => {
        setElapsedMs(Date.now() - startTsRef.current)
      }, 200)

      setStatus('Recording…')
    } catch (e) {
      setStatus('Ready')
      setPermissionError('Microphone permission denied or unavailable.')
    }
  }

  async function stopRecordingAndSend() {
    if (!mediaRecorderRef.current) return

    setStatus('Stopping…')
    setIsRecording(false)

    if (intervalRef.current) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    const recorder = mediaRecorderRef.current

    const stopped = new Promise((resolve) => {
      recorder.addEventListener('stop', resolve, { once: true })
    })

    recorder.stop()
    await stopped

    const webmBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' })

    setIsSending(true)
    setStatus('Converting to WAV…')

    try {
      const wavBlob = await blobToWav(webmBlob)
      setLastWavBytes(wavBlob.size)

      const fd = new FormData()
      fd.append('file', new File([wavBlob], 'audio.wav', { type: 'audio/wav' }))

      if (sendMode === 'review') {
        setStatus('Sending to /transcribe…')
        const res = await fetch(`${API_BASE_URL}/transcribe`, {
          method: 'POST',
          body: fd
        })

        if (!res.ok) {
          const msg = await res.text()
          throw new Error(msg || `Request failed: ${res.status}`)
        }

        const data = await res.json()
        const t = String(data?.text || '').trim()
        setDraftText(t)
        setStatus('Review transcription, then send')
        return
      }

      setStatus('Sending to /voice/stream…')
      const res = await fetch(`${API_BASE_URL}/voice/stream`, {
        method: 'POST',
        body: fd
      })

      if (!res.ok) {
        const text = await res.text()
        throw new Error(text || `Request failed: ${res.status}`)
      }

      const userText = decodeHeaderValue(res.headers.get('x-user-text'))
      if (userText) {
        setMessages((prev) => {
          const next = [...prev]
          if (userText) next.push({ id: makeId(), role: 'user', text: userText, ts: Date.now() })
          return next
        })
      }

      const requestId = res.headers.get('x-request-id') || ''
      const assistantMsgId = makeId()
      setMessages((prev) => [...prev, { id: assistantMsgId, role: 'assistant', text: '', ts: Date.now() }])

      const textAbort = new AbortController()
      const textTask = (async () => {
        if (!requestId) return
        const tr = await fetch(`${API_BASE_URL}/assistant-text/stream/${requestId}`, {
          headers: { Accept: 'text/event-stream' },
          signal: textAbort.signal
        })
        if (!tr.ok) return
        const r = tr.body?.getReader?.()
        if (!r) return

        const dec = new TextDecoder()
        let buf = ''
        while (true) {
          const { value, done } = await r.read()
          if (done) break
          buf += dec.decode(value, { stream: true })
          let idx
          while ((idx = buf.indexOf('\n\n')) >= 0) {
            const raw = buf.slice(0, idx)
            buf = buf.slice(idx + 2)
            const line = raw
              .split('\n')
              .map((l) => l.replace(/\r$/, ''))
              .find((l) => l.startsWith('data:'))
            if (!line) continue
            const data = line.slice(5)
            if (data === '[DONE]') return
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, text: (m.text || '') + data } : m))
            )
          }
        }
      })()

      const sampleRate = Number(res.headers.get('x-audio-sample-rate') || 16000)

      const reader = res.body?.getReader?.()
      if (!reader) throw new Error('Streaming not supported by browser')

      const audioCtx = new (window.AudioContext || window.webkitAudioContext)()
      await audioCtx.resume().catch(() => {})
      let nextTime = audioCtx.currentTime + 0.08
      const pcmChunks = []

      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        if (!value || value.byteLength === 0) continue

        const u8 = value instanceof Uint8Array ? value : new Uint8Array(value)
        pcmChunks.push(u8)

        const samples = pcm16ToFloat32(u8)
        if (samples.length) {
          const buf = audioCtx.createBuffer(1, samples.length, sampleRate)
          buf.getChannelData(0).set(samples)
          const src = audioCtx.createBufferSource()
          src.buffer = buf
          src.connect(audioCtx.destination)
          const startAt = Math.max(nextTime, audioCtx.currentTime + 0.02)
          src.start(startAt)
          nextTime = startAt + samples.length / sampleRate
        }
      }

      const outBlob = pcm16ChunksToWavBlob(pcmChunks, sampleRate)
      const url = URL.createObjectURL(outBlob)

      if (responseUrl) URL.revokeObjectURL(responseUrl)
      setResponseUrl(url)
      setStatus('Done. Tap play.')

      textAbort.abort()
      await textTask.catch(() => {})
    } catch (e) {
      setStatus('Error')
      setPermissionError(String(e?.message || e))
      setMessages((prev) => [
        ...prev,
        { id: makeId(), role: 'error', text: String(e?.message || e), ts: Date.now() }
      ])
    } finally {
      setIsSending(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 overflow-hidden">
      <div className="absolute inset-0 opacity-50">
        <div className="absolute -top-40 -left-40 h-96 w-96 rounded-full bg-fuchsia-600/30 blur-3xl animate-floaty" />
        <div className="absolute top-40 -right-48 h-[28rem] w-[28rem] rounded-full bg-cyan-500/20 blur-3xl animate-floaty" style={{ animationDelay: '1.2s' }} />
        <div className="absolute bottom-[-10rem] left-1/2 h-[34rem] w-[34rem] -translate-x-1/2 rounded-full bg-indigo-600/20 blur-3xl animate-floaty" style={{ animationDelay: '2.4s' }} />
      </div>

      <div className="relative mx-auto flex min-h-screen max-w-5xl flex-col px-6 py-10">
        <header className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-cyan-400/80 to-fuchsia-500/80 p-[1px]">
              <div className="h-full w-full rounded-xl bg-slate-950 flex items-center justify-center">
                <Sparkles className="h-5 w-5" />
              </div>
            </div>
            <div>
              <div className="text-lg font-semibold leading-tight">Voice Agent</div>
              <div className="text-xs text-slate-400">Whisper · Rasa · DeepSeek · Piper</div>
            </div>
          </div>

          <div className="hidden sm:flex items-center gap-2 text-xs text-slate-400">
            <UploadCloud className="h-4 w-4" />
            <span>{API_BASE_URL}</span>
          </div>
        </header>

        <main className="flex flex-1 items-center justify-center py-10">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: 'easeOut' }}
            className="w-full max-w-5xl rounded-3xl border border-white/10 bg-white/5 p-6 shadow-2xl shadow-black/30 backdrop-blur"
          >
            <div className="flex items-start justify-between gap-6">
              <div>
                <div className="text-2xl font-semibold">Talk to your assistant</div>
                <div className="mt-1 text-sm text-slate-400">{subtitle}</div>
              </div>
              <div className="text-right">
                <div className="text-xs text-slate-400">Status</div>
                <div className="mt-1 text-sm font-medium">{status}</div>
              </div>
            </div>

            <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div>

            <div className="mt-5 flex flex-wrap items-center gap-3">
              <div className="text-xs text-slate-400">Send mode</div>
              <div className="flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1">
                <select
                  value={sendMode}
                  onChange={(e) => {
                    setSendMode(e.target.value)
                    setDraftText('')
                  }}
                  className="bg-transparent text-xs text-slate-200 outline-none"
                >
                  <option value="auto">Auto (send voice)</option>
                  <option value="review">Review (edit text)</option>
                </select>
              </div>
            </div>

            <div className="mt-8 flex items-center justify-center">
              <div className="relative">
                <AnimatePresence>
                  {isRecording && (
                    <motion.div
                      key="pulse"
                      initial={{ opacity: 0, scale: 0.9 }}
                      animate={{ opacity: 1, scale: [1, 1.08, 1] }}
                      exit={{ opacity: 0, scale: 0.9 }}
                      transition={{ duration: 1.2, repeat: Infinity, ease: 'easeInOut' }}
                      className="absolute inset-0 rounded-full bg-gradient-to-br from-fuchsia-500/30 to-cyan-400/30 blur-xl"
                    />
                  )}
                </AnimatePresence>

                <motion.button
                  whileTap={{ scale: 0.98 }}
                  whileHover={{ scale: 1.02 }}
                  disabled={!supported || isSending}
                  onClick={isRecording ? stopRecordingAndSend : startRecording}
                  className={
                    'relative flex h-20 w-20 items-center justify-center rounded-full border border-white/10 ' +
                    'bg-gradient-to-br from-white/10 to-white/5 shadow-lg shadow-black/40 ' +
                    (isSending ? 'opacity-60' : '')
                  }
                >
                  <div className="absolute inset-0 rounded-full bg-gradient-to-br from-cyan-400/30 to-fuchsia-500/30 opacity-70" />
                  <div className="relative">
                    {isRecording ? (
                      <Square className="h-7 w-7" />
                    ) : (
                      <Mic className="h-7 w-7" />
                    )}
                  </div>
                </motion.button>
              </div>
            </div>

            <div className="mt-4 flex items-center justify-center gap-3 text-sm text-slate-300">
              <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1">
                {isRecording ? 'Recording' : 'Idle'}
              </div>
              <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1 tabular-nums">
                {formatMs(elapsedMs)}
              </div>
              <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1 tabular-nums">
                {lastWavBytes ? `${Math.round(lastWavBytes / 1024)} KB WAV` : '—'}
              </div>
            </div>

            <AnimatePresence>
              {responseUrl && (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: 10 }}
                  transition={{ duration: 0.4 }}
                  className="mt-8 rounded-2xl border border-white/10 bg-slate-950/40 p-4"
                >
                  <div className="flex items-center justify-between gap-4">
                    <div className="flex items-center gap-2">
                      <Volume2 className="h-4 w-4 text-slate-300" />
                      <div className="text-sm font-medium">Assistant audio response</div>
                    </div>
                    <a
                      className="text-xs text-cyan-300 hover:text-cyan-200"
                      href={responseUrl}
                      download="response.wav"
                    >
                      Download WAV
                    </a>
                  </div>
                  <audio ref={audioRef} className="mt-3 w-full" controls src={responseUrl} />
                </motion.div>
              )}
            </AnimatePresence>

            <div className="mt-6 text-xs text-slate-500">
              Tip: Keep your message short (1–5 seconds) for faster STT + TTS.
            </div>

            {sendMode === 'review' && (
              <div className="mt-4 rounded-2xl border border-white/10 bg-slate-950/40 p-4">
                <div className="text-sm font-medium">Edit before sending</div>
                <textarea
                  value={draftText}
                  onChange={(e) => setDraftText(e.target.value)}
                  placeholder="Your transcription will appear here…"
                  className="mt-3 h-24 w-full resize-none rounded-xl border border-white/10 bg-slate-950/40 px-3 py-2 text-sm text-slate-100 outline-none placeholder:text-slate-500"
                />
                <div className="mt-3 flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setDraftText('')
                      setStatus('Ready')
                    }}
                    className="rounded-full border border-white/10 bg-white/5 px-4 py-2 text-xs text-slate-300 hover:bg-white/10"
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    disabled={isSending || !draftText.trim()}
                    onClick={async () => {
                      const t = draftText
                      setDraftText('')
                      await sendTextToAssistant(t)
                    }}
                    className="rounded-full border border-cyan-300/30 bg-cyan-500/10 px-4 py-2 text-xs text-slate-50 hover:bg-cyan-500/15 disabled:opacity-60"
                  >
                    Send
                  </button>
                </div>
              </div>
            )}

              </div>

              <div className="rounded-2xl border border-white/10 bg-slate-950/30 p-4 shadow-inner shadow-black/40">
                <div className="flex items-center justify-between gap-3">
                  <div className="text-sm font-semibold">Conversation</div>
                  <button
                    type="button"
                    onClick={() => setMessages([])}
                    className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs text-slate-300 hover:bg-white/10"
                  >
                    Clear
                  </button>
                </div>

                <div className="mt-3 h-[22rem] overflow-y-auto pr-1" ref={chatScrollRef}>
                  {messages.length === 0 ? (
                    <div className="mt-10 text-center text-sm text-slate-500">
                      Record a message to start the chat.
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {messages.map((m) => {
                        const isUser = m.role === 'user'
                        const isError = m.role === 'error'
                        return (
                          <div key={m.id} className={isUser ? 'flex justify-end' : 'flex justify-start'}>
                            <div
                              className={
                                'max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ' +
                                (isError
                                  ? 'border border-rose-500/30 bg-rose-500/10 text-rose-100'
                                  : isUser
                                    ? 'border border-cyan-300/30 bg-cyan-500/10 text-slate-50 shadow-[0_0_25px_rgba(34,211,238,0.10)]'
                                    : 'border border-fuchsia-300/30 bg-fuchsia-500/10 text-slate-50 shadow-[0_0_25px_rgba(217,70,239,0.10)]')
                              }
                            >
                              <div className="mb-1 text-[11px] text-slate-300/80">
                                {isError ? 'Error' : isUser ? 'You' : 'Assistant'}
                              </div>
                              {isUser || isError ? (
                                <div className="whitespace-pre-wrap">{m.text}</div>
                              ) : (
                                <ReactMarkdown>{m.text || ''}</ReactMarkdown>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>

                <div className="mt-3 rounded-2xl border border-white/10 bg-white/5 p-3">
                  <div className="text-xs text-slate-400">Send a text command</div>
                  <div className="mt-2 flex items-center gap-2">
                    <input
                      value={typedText}
                      onChange={(e) => setTypedText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          const t = typedText
                          setTypedText('')
                          sendTextToAssistant(t)
                        }
                      }}
                      placeholder="Type here (English)…"
                      className="w-full rounded-xl border border-white/10 bg-slate-950/40 px-3 py-2 text-sm text-slate-100 outline-none placeholder:text-slate-500"
                    />
                    <button
                      type="button"
                      disabled={isSending || !typedText.trim()}
                      onClick={() => {
                        const t = typedText
                        setTypedText('')
                        sendTextToAssistant(t)
                      }}
                      className="rounded-xl border border-fuchsia-300/30 bg-fuchsia-500/10 px-4 py-2 text-sm text-slate-50 hover:bg-fuchsia-500/15 disabled:opacity-60"
                    >
                      Send
                    </button>
                  </div>
                </div>

                <div className="mt-3 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs text-slate-400">
                  Your spoken text and the bot reply will appear here.
                </div>
              </div>
            </div>
          </motion.div>
        </main>

        <footer className="text-center text-xs text-slate-500">
          If you see a CORS error, confirm the backend is running on <span className="text-slate-300">:8000</span> and your browser is on <span className="text-slate-300">:5173</span>.
        </footer>
      </div>
    </div>
  )
}
