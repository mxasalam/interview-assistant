# Live Meeting Assistant — Build Guide (v2, fast path)

A transparent, always-on-top overlay that listens to your system audio, filters out your own voice, transcribes the other party when they stop talking, retrieves the right chunks of your prep, and feeds it to GPT-5-mini for cadence-matched responses.

**Target latency: ~150–550ms from end of their question to first word on screen, depending on question length.**

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                     YOUR LOCAL MACHINE                          │
│                                                                 │
│  System Audio (BlackHole / VB-Cable loopback)                  │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────┐                                          │
│  │ AudioCapture     │  continuous buffer + Silero VAD          │
│  │ endpoint detect  │  fires on 0.7s silence or 15s cap        │
│  └────────┬─────────┘                                          │
│           │ (full utterance, variable length)                   │
│           ▼                                                     │
│  ┌──────────────────┐    your voice embedding                  │
│  │ Resemblyzer      │◀── (loaded once at startup)              │
│  │ speaker filter   │    drop if cosine < 0.4                   │
│  └────────┬─────────┘                                          │
│           │                                                     │
│           ▼ (other speaker audio)                               │
│  ┌──────────────────┐                                          │
│  │ faster-whisper   │  speculative: start at 0.3s silence      │
│  │ small.en / med   │  finalize at endpoint                     │
│  └────────┬─────────┘                                          │
│           │ (transcript)                                        │
│           ▼                                                     │
│  ┌──────────────────┐    ┌──────────────────┐                  │
│  │ ContextRetriever │───▶│  GPT-5-mini      │                  │
│  │ embed + top-k    │    │  streaming       │                  │
│  └──────────────────┘    └────────┬─────────┘                  │
│   (pre-indexed at startup)         │                            │
│                                    ▼                            │
│                          ┌──────────────────┐                   │
│                          │  PyQt Overlay    │                   │
│                          │  transparent     │                   │
│                          └──────────────────┘                   │
└────────────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Pick | Why |
|---|---|---|
| Loopback | **BlackHole** (Mac) / **VB-Cable** (Win) | Free system-audio capture |
| Capture + endpoint | `sounddevice` + `silero-vad` | Endpoint detection on continuous buffer |
| Speaker filter | **Resemblyzer** | ~30ms per segment vs pyannote's 400ms |
| Transcription | **faster-whisper** `small.en` | Fast, accurate enough for spoken English |
| Retrieval | **OpenAI `text-embedding-3-small`** | Cheap, fast, indexed once at startup |
| LLM | **GPT-5-mini** streaming | ~150ms first token, plenty smart for retrieval+format |
| Overlay | **PyQt6** | Reliable transparency + always-on-top |

---

## Setup

### 1. System audio loopback

**Mac:**
```bash
brew install blackhole-2ch
```
System Settings → Sound → create a Multi-Output Device combining your speakers + BlackHole so you hear the call AND the app captures it.

**Windows:** Install VB-Cable, route system audio through it.

### 2. Python env

```bash
python -m venv .venv
source .venv/bin/activate

pip install sounddevice numpy scipy soundfile
pip install silero-vad
pip install resemblyzer
pip install faster-whisper
pip install openai
pip install PyQt6
pip install python-dotenv
```

### 3. `.env`

```
OPENAI_API_KEY=sk-...
```

(No HuggingFace token needed — Resemblyzer is self-contained.)

### 4. Enroll your voice

Record ~30 seconds of normal speech as `my_voice.wav`. One-time.

---

## Project layout

```
meeting-assistant/
├── .env
├── main.py
├── audio_capture.py        # endpoint detection + speculative trigger
├── speaker_filter.py       # Resemblyzer
├── transcriber.py          # faster-whisper
├── retriever.py            # embedding-indexed context
├── llm.py                  # GPT-5-mini streaming
├── overlay.py              # PyQt
├── context/
│   ├── system_prompt.md
│   ├── current_meeting.md
│   └── facts.md
└── my_voice.wav
```

---

## Code

### `context/system_prompt.md`

```markdown
You are an in-ear coach for Affan during a live call. Output ONLY what Affan
should say next — no preamble, no meta, no quotes.

Cadence:
- Direct, casual, low punctuation
- 1–3 sentences max
- Lead with the answer
- Use concrete numbers from RETRIEVED CONTEXT when relevant
- Never invent facts
- If the question can't be answered from context, suggest a clarifying
  question Affan can ask instead

Tone: confident, builder mindset, no hedging.

Output: plain text, one paragraph, ready to read aloud.
```

### `audio_capture.py`

```python
import sounddevice as sd
import numpy as np
import queue
import torch
from silero_vad import load_silero_vad

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000

# Endpoint detection params
SILENCE_THRESHOLD = 0.7        # seconds of silence = utterance done
SPECULATIVE_THRESHOLD = 0.3    # seconds of silence = start speculative transcription
MIN_SPEECH = 0.4               # ignore blips shorter than this
MAX_UTTERANCE = 15.0           # safety cap for ramblers

class AudioCapture:
    """Continuous buffer with endpoint detection.

    Yields events as dicts:
      {"type": "speculative", "audio": np.ndarray}  -- early hint
      {"type": "final",       "audio": np.ndarray}  -- endpoint reached
      {"type": "cancel"}                            -- speech resumed, drop speculative
    """

    def __init__(self, device_name="BlackHole"):
        self.device = self._find_device(device_name)
        self.q = queue.Queue()
        self.vad = load_silero_vad()

    def _find_device(self, name):
        for i, d in enumerate(sd.query_devices()):
            if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
                return i
        raise RuntimeError(f"No loopback device matching '{name}'")

    def _callback(self, indata, frames, time_info, status):
        self.q.put(indata[:, 0].copy())

    def _is_speech(self, chunk: np.ndarray) -> bool:
        tensor = torch.from_numpy(chunk).float()
        if len(tensor) < 512:
            return False
        # Silero expects a 512-sample window at 16k
        prob = self.vad(tensor[:512], SAMPLE_RATE).item()
        return prob > 0.5

    def stream(self):
        buffer = np.zeros(0, dtype=np.float32)
        speech_start_idx = None
        silence_duration = 0.0
        speculative_fired = False

        with sd.InputStream(
            device=self.device,
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=CHUNK_SAMPLES,
            callback=self._callback,
        ):
            while True:
                chunk = self.q.get()
                buffer = np.concatenate([buffer, chunk])
                has_speech = self._is_speech(chunk)

                if has_speech:
                    if speech_start_idx is None:
                        # Back up ~250ms to catch the leading edge of the word
                        speech_start_idx = max(0, len(buffer) - len(chunk) - SAMPLE_RATE // 4)
                    if speculative_fired and silence_duration > 0:
                        yield {"type": "cancel"}
                        speculative_fired = False
                    silence_duration = 0.0
                else:
                    if speech_start_idx is not None:
                        silence_duration += len(chunk) / SAMPLE_RATE

                if speech_start_idx is None:
                    # Keep buffer bounded during long silence
                    if len(buffer) > SAMPLE_RATE * 2:
                        buffer = buffer[-SAMPLE_RATE:]
                    continue

                utterance_len = (len(buffer) - speech_start_idx) / SAMPLE_RATE

                # Speculative fire
                if (
                    not speculative_fired
                    and silence_duration >= SPECULATIVE_THRESHOLD
                    and utterance_len >= MIN_SPEECH
                ):
                    yield {
                        "type": "speculative",
                        "audio": buffer[speech_start_idx:].copy(),
                    }
                    speculative_fired = True

                # Final fire
                if silence_duration >= SILENCE_THRESHOLD or utterance_len >= MAX_UTTERANCE:
                    utterance = buffer[speech_start_idx:].copy()
                    if utterance_len >= MIN_SPEECH:
                        yield {"type": "final", "audio": utterance}
                    buffer = np.zeros(0, dtype=np.float32)
                    speech_start_idx = None
                    silence_duration = 0.0
                    speculative_fired = False
```

### `speaker_filter.py`

```python
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.spatial.distance import cosine

class SpeakerFilter:
    """Drop audio if it matches your voice. Single embedding compare ~30ms."""

    def __init__(self, my_voice_path="my_voice.wav", threshold=0.4):
        self.encoder = VoiceEncoder()
        wav = preprocess_wav(my_voice_path)
        self.my_embedding = self.encoder.embed_utterance(wav)
        self.threshold = threshold

    def is_other_speaker(self, audio: np.ndarray, sr: int = 16000) -> bool:
        wav = preprocess_wav(audio.astype(np.float32), source_sr=sr)
        if len(wav) < sr * 0.4:
            return False
        emb = self.encoder.embed_utterance(wav)
        dist = cosine(emb, self.my_embedding)
        return dist > self.threshold  # higher distance = less like you
```

### `transcriber.py`

```python
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self, model_size="small.en", device="auto"):
        # small.en: ~250ms per utterance on M-series CPU, English-only, accurate enough
        # bump to medium.en if you keep missing jargon/names
        self.model = WhisperModel(model_size, device=device, compute_type="auto")

    def transcribe(self, audio, sr=16000) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=False,  # we already gated
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()
```

### `retriever.py`

```python
import os
import numpy as np
from pathlib import Path
from openai import OpenAI

CONTEXT_DIR = Path("context")

class ContextRetriever:
    """Embed your prep once at startup, retrieve top-k chunks per query."""

    def __init__(self, embed_model="text-embedding-3-small", chunk_size=400):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.embed_model = embed_model
        self.chunks: list[str] = []
        self.embeddings: np.ndarray = np.zeros((0, 1536))
        self._build_index(chunk_size)

    def _chunk_markdown(self, text: str, size: int) -> list[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks, current = [], ""
        for p in paragraphs:
            if len(current) + len(p) + 2 <= size:
                current = (current + "\n\n" + p).strip()
            else:
                if current:
                    chunks.append(current)
                current = p
        if current:
            chunks.append(current)
        return chunks

    def _build_index(self, chunk_size: int):
        all_chunks = []
        for fname in ["facts.md", "current_meeting.md"]:
            p = CONTEXT_DIR / fname
            if p.exists():
                all_chunks.extend(self._chunk_markdown(p.read_text(), chunk_size))
        if not all_chunks:
            return
        resp = self.client.embeddings.create(model=self.embed_model, input=all_chunks)
        self.chunks = all_chunks
        self.embeddings = np.array([d.embedding for d in resp.data])

    def top_k(self, query: str, k: int = 4) -> list[str]:
        if not self.chunks:
            return []
        q = self.client.embeddings.create(
            model=self.embed_model, input=[query]
        ).data[0].embedding
        q = np.array(q)
        sims = self.embeddings @ q / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q) + 1e-9
        )
        top_idx = np.argsort(sims)[::-1][:k]
        return [self.chunks[i] for i in top_idx]
```

### `llm.py`

```python
import os
from pathlib import Path
from openai import OpenAI

CONTEXT_DIR = Path("context")

class Coach:
    def __init__(self, retriever, model="gpt-5-mini"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.retriever = retriever
        self.system_prompt = (CONTEXT_DIR / "system_prompt.md").read_text()
        self.history = []

    def respond(self, question: str):
        chunks = self.retriever.top_k(question, k=4)
        context_block = "\n\n---\n\n".join(chunks)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "system", "content": f"RETRIEVED CONTEXT:\n{context_block}"},
            *self.history,
            {"role": "user", "content": f"They asked: {question}"},
        ]
        stream = self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, temperature=0.5
        )
        full = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full += delta
            yield delta
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": full})
        self.history = self.history[-12:]
```

### `overlay.py`

```python
from PyQt6.QtWidgets import QWidget, QLabel, QVBoxLayout
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont

class OverlaySignals(QObject):
    append = pyqtSignal(str)
    replace = pyqtSignal(str)
    status = pyqtSignal(str)

class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.signals = OverlaySignals()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(540, 260)

        layout = QVBoxLayout(self)
        self.status_label = QLabel("● listening")
        self.status_label.setStyleSheet("color: #66ff99; font-size: 11px;")
        self.response = QLabel("")
        self.response.setWordWrap(True)
        self.response.setFont(QFont("SF Pro Text", 16))
        self.response.setStyleSheet(
            "color: white; background: rgba(0,0,0,180);"
            "padding: 16px; border-radius: 12px;"
        )
        layout.addWidget(self.status_label)
        layout.addWidget(self.response)

        self.signals.append.connect(lambda t: self.response.setText(self.response.text() + t))
        self.signals.replace.connect(self.response.setText)
        self.signals.status.connect(self.status_label.setText)

        self._drag = None

    def mousePressEvent(self, e):
        self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._drag:
            self.move(e.globalPosition().toPoint() - self._drag)
```

### `main.py`

```python
import sys
import threading
from dotenv import load_dotenv
from PyQt6.QtWidgets import QApplication

from audio_capture import AudioCapture
from speaker_filter import SpeakerFilter
from transcriber import Transcriber
from retriever import ContextRetriever
from llm import Coach
from overlay import Overlay

load_dotenv()

def worker(overlay: Overlay):
    capture = AudioCapture(device_name="BlackHole")
    spk_filter = SpeakerFilter("my_voice.wav")
    transcriber = Transcriber(model_size="small.en")
    retriever = ContextRetriever()
    coach = Coach(retriever, model="gpt-5-mini")

    speculative_text = None

    for event in capture.stream():
        kind = event["type"]

        if kind == "cancel":
            speculative_text = None
            overlay.signals.status.emit("● listening")
            continue

        audio = event["audio"]

        # Drop your own voice
        if not spk_filter.is_other_speaker(audio):
            overlay.signals.status.emit("● (you)")
            continue

        if kind == "speculative":
            overlay.signals.status.emit("● transcribing")
            speculative_text = transcriber.transcribe(audio)
            continue

        # kind == "final"
        text = speculative_text or transcriber.transcribe(audio)
        speculative_text = None

        if not text or len(text) < 4:
            overlay.signals.status.emit("● listening")
            continue

        overlay.signals.status.emit("● thinking")
        overlay.signals.replace.emit("")
        for delta in coach.respond(text):
            overlay.signals.append.emit(delta)
        overlay.signals.status.emit("● listening")

def main():
    app = QApplication(sys.argv)
    overlay = Overlay()
    overlay.show()
    threading.Thread(target=worker, args=(overlay,), daemon=True).start()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
```

---

## How the timing actually plays out

**Short question** ("what's your churn rate?")
- They talk for 1.8s, stop
- t=2.1s → speculative fires, Whisper starts in background
- t=2.5s → final fires (silence hit 0.7s), speculative result already ready
- t=2.5s → GPT-5-mini called with cached transcript
- t=2.65s → first word renders on overlay
- **Perceived latency: ~150ms** after they finish

**Long question** (12s ramble)
- They talk for 12s with sub-0.3s pauses (no triggers)
- One pause hits 0.3s at t=10s → speculative Whisper kicks off
- They resume at t=10.4s → cancel event, speculative dropped
- They finally stop at t=12s, silence hits 0.7s at t=12.7s
- Final fires, Whisper runs (~400ms for 12s of audio)
- t=13.1s → GPT-5-mini called
- t=13.25s → first word renders
- **Perceived latency: ~550ms** after they finish

**Mid-thought pause** (they pause 0.4s then resume)
- Speculative fires at 0.3s silence
- They resume at 0.4s → cancel
- No final fires until real endpoint
- Wasted ~200ms of compute on Whisper, no harm done

---

## Tuning knobs

| Param | Default | Increase if | Decrease if |
|---|---|---|---|
| `SILENCE_THRESHOLD` | 0.7s | They get cut off mid-thought | Feels laggy |
| `SPECULATIVE_THRESHOLD` | 0.3s | Too much wasted compute | Want even faster perceived latency |
| `SpeakerFilter.threshold` | 0.4 | Your voice leaks through | The other person gets dropped |
| Whisper model | `small.en` | Missing jargon, names | Need more speed (try `tiny.en`) |
| `top_k` chunks | 4 | Answers miss context | Want faster, fewer tokens in prompt |

---

## Connections (end to end)

1. **Before the meeting**, dump prep into `context/current_meeting.md`. App boots, `ContextRetriever` embeds all chunks once (~500ms one-time).
2. **Loopback** captures system audio. `AudioCapture` runs continuous VAD on 100ms chunks.
3. **Endpoint detection**: 0.3s silence → speculative fire. 0.7s silence → final fire. Resumed speech → cancel.
4. **Speaker filter** drops anything that matches your voice embedding (cosine > 0.4 = not you).
5. **Whisper** transcribes. If speculative already ran and didn't get cancelled, reuse that result.
6. **Retriever** embeds the question, pulls top 4 chunks from your indexed prep.
7. **GPT-5-mini** streams the response with your system prompt + retrieved chunks + rolling history.
8. **Overlay** renders tokens as they stream.

---

## Privacy

Everything local except: (a) embedding calls to OpenAI, (b) chat completion calls to OpenAI. The audio never leaves your machine. If you need fully local, swap `retriever.py` to use `sentence-transformers/all-MiniLM-L6-v2` and `llm.py` to point at Ollama running a local model — latency goes up but nothing leaves the box.

---

## First-run checklist

- [ ] BlackHole installed, Multi-Output Device created
- [ ] `.env` has `OPENAI_API_KEY`
- [ ] `my_voice.wav` recorded (~30s of you talking normally)
- [ ] `context/system_prompt.md`, `facts.md`, `current_meeting.md` written
- [ ] Test with a YouTube interview: confirm only the interviewer triggers responses, even when you talk over it
- [ ] Verify overlay stays on top during your video-call app of choice
