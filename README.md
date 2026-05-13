# Interview Assistant

A real-time interview coaching overlay for macOS. Listens to your call audio, transcribes the interviewer's questions, retrieves matching answers from your pre-built Q&A library, and streams them on a transparent always-on-top overlay.

Built for speed — ~150ms perceived latency on short questions, ~550ms on long ones.

## How it works

```
System Audio (BlackHole loopback)
        │
        ▼
  Voice Activity Detection (Silero VAD)
        │
        ▼
  Speaker Filter (Resemblyzer)  ← drops your voice, keeps interviewer
        │
        ▼
  Transcription (faster-whisper)
        │
        ▼
  Context Retrieval (OpenAI embeddings)  ← matches against your Q&A library
        │
        ▼
  Answer Streaming (GPT-5.4-nano)  ← returns exact match or synthesizes from context
        │
        ▼
  Transparent Overlay (PyQt6)  ← scrollable, draggable, always-on-top
```

### Two input modes

- **Audio** — automatic. Listens to the call, detects when the interviewer stops talking, transcribes, retrieves, and streams the answer.
- **Text** — manual fallback. Type the question into the input field at the bottom of the overlay. Same pipeline, just skips audio capture.

### Three-tier answer logic

1. **Direct match** — finds a question in your Q&A library with the same anchor. Returns the pre-written answer exactly as written.
2. **Synthesize** — no direct match. Builds an answer from facts, metrics, stories, and frameworks across your library. Same cadence and tone. Never invents.
3. **Redirect** — context has nothing relevant. Suggests a clarifying question you can ask instead.

## Quick start

```bash
# 1. Install system audio loopback
brew install blackhole-2ch
# Then: Audio MIDI Setup → Create Multi-Output Device → check speakers + BlackHole

# 2. Clone and install
git clone https://github.com/AffanSyed321/interview-assistant.git
cd interview-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# Edit .env and add your OpenAI API key

# 4. Record your voice (one-time, 30 seconds)
python record_voice.py

# 5. Run
python main.py
```

See [SETUP.md](SETUP.md) for detailed instructions, tuning knobs, and troubleshooting.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Entry point. Starts overlay, wires up audio + text input |
| `audio_capture.py` | Continuous system audio capture with Silero VAD endpoint detection |
| `speaker_filter.py` | Resemblyzer voice embedding — drops your voice, keeps the interviewer |
| `transcriber.py` | faster-whisper speech-to-text (small.en model) |
| `retriever.py` | Embeds Q&A library at startup, retrieves top-k chunks per query |
| `llm.py` | GPT-5.4-nano streaming with system prompt + retrieved context |
| `overlay.py` | PyQt6 transparent overlay — scrollable response area + text input |
| `record_voice.py` | Helper script to record your 30s voice sample |
| `context/system_prompt.md` | LLM behavior instructions (tiered retrieval logic) |
| `context/qa_library.md` | Your full Q&A library — the knowledge base |
| `context/facts.md` | Extra facts and metrics (optional) |
| `context/current_meeting.md` | Meeting-specific prep notes (optional) |

## Per-machine setup

These files are gitignored and need to be created on each machine:

| File | How to create |
|---|---|
| `.env` | Copy `.env.example`, add your OpenAI API key |
| `my_voice.wav` | Run `python record_voice.py` and speak for 30 seconds |

## Before each interview

1. Set audio output to the Multi-Output Device
2. Update `context/current_meeting.md` with meeting-specific prep (optional)
3. `source .venv/bin/activate && python main.py`
4. Position the overlay on screen
5. Start the call

## Stack

| Component | Tool | Why |
|---|---|---|
| Audio loopback | BlackHole 2ch | Free, reliable macOS system audio capture |
| Voice activity | Silero VAD | Fast endpoint detection on continuous audio |
| Speaker filter | Resemblyzer | ~30ms voice comparison vs pyannote's 400ms |
| Transcription | faster-whisper small.en | Fast, accurate for spoken English |
| Embeddings | OpenAI text-embedding-3-small | Cheap, fast, one-time index at startup |
| LLM | GPT-5.4-nano | Fast streaming, good at retrieval + formatting |
| Overlay | PyQt6 | Native transparency + always-on-top on macOS |

## Requirements

- macOS (BlackHole is Mac-only; use VB-Cable on Windows)
- Python 3.10+
- OpenAI API key
- ~30 second voice recording

## License

MIT License. Feel free to use and distribute.
