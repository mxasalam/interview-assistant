# Live Interview Assistant — Setup Guide

A transparent, always-on-top overlay that listens to system audio during a live call, filters out your voice, transcribes the interviewer, retrieves the best-matching answer from your Q&A library, and streams it on screen.

Two input modes:
- **Audio mode** — fully automatic, listens to the call and responds when the interviewer stops talking
- **Text mode** — type the question manually if audio didn't pick it up

---

## What's in the folder

```
Assistant/
├── main.py                  # Entry point — run this
├── audio_capture.py         # System audio capture + voice activity detection
├── speaker_filter.py        # Filters out your voice, keeps the interviewer
├── transcriber.py           # Whisper speech-to-text
├── retriever.py             # Embeds your Q&A library, retrieves matching answers
├── llm.py                   # GPT-5.4-nano streaming (retrieval + formatting)
├── overlay.py               # PyQt6 transparent overlay with scrolling + text input
├── record_voice.py          # Helper to record your 30s voice sample
├── requirements.txt         # Python dependencies
├── .env                     # Your OpenAI API key (DO NOT share this file)
├── .env.example             # Template for the API key
├── context/
│   ├── system_prompt.md     # Instructions for the LLM (retrieval-first behavior)
│   ├── qa_library.md        # Your full Q&A library (converted from the docx)
│   ├── facts.md             # Extra facts/metrics (optional)
│   └── current_meeting.md   # Meeting-specific prep (optional)
└── my_voice.wav             # Your voice sample (you create this — see Step 3)
```

---

## Setup (do all of this on the target Mac)

### Step 1 — Install BlackHole (system audio loopback)

BlackHole lets the app hear what's playing through your speakers (the interviewer's voice on Zoom/Meet/Teams).

```bash
brew install blackhole-2ch
```

Then configure the Multi-Output Device:

1. Open **Audio MIDI Setup** (Spotlight → "Audio MIDI Setup")
2. Click the **+** button at bottom left → **Create Multi-Output Device**
3. Check both:
   - Your normal speakers/headphones (so you still hear the call)
   - **BlackHole 2ch** (so the app can capture the audio)
4. Go to **System Settings → Sound → Output** and select the new **Multi-Output Device**

You need to select this Multi-Output Device as your output **before every call**. After the call, switch back to your normal speakers.

---

### Step 2 — Python environment + dependencies

```bash
cd /path/to/Assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs: sounddevice, numpy, scipy, soundfile, silero-vad, resemblyzer, faster-whisper, openai, PyQt6, python-dotenv, torch.

---

### Step 3 — Record your voice sample

The app needs ~30 seconds of your normal speaking voice to tell you apart from the interviewer.

```bash
source .venv/bin/activate
python record_voice.py
```

- Speak normally for 30 seconds (read something aloud, talk about your day, anything)
- Press Ctrl+C to stop early if needed
- Saves as `my_voice.wav` in the project folder
- **One-time setup** — you don't need to redo this unless your mic changes significantly

---

### Step 4 — OpenAI API key

The `.env` file should already contain your key. If you need to update it:

```bash
# Edit .env and set:
OPENAI_API_KEY=sk-your-key-here
```

This key is used for:
- Embedding your Q&A library at startup (text-embedding-3-small)
- Streaming answers during the call (gpt-5.4-nano)

---

### Step 5 — Update your Q&A library (optional)

Your interview Q&A is already loaded in `context/qa_library.md`. To update it:

- Edit `context/qa_library.md` directly, or
- Replace the file with updated content

Format the library uses:
```
Q: [tag] The question text
A: The answer text
A: Continuation of the answer (multi-paragraph answers use multiple A: lines)
↳ Follow-up: A follow-up question
A: The follow-up answer
```

There are a few `[NEEDS INPUT]` placeholders to fill in:
- How long you've been in Texas (Domain 1)
- Relocation phrasing (Domain 2)
- Average deal value at Hoegger (Domain 4)
- Salary numbers per role (Domain 2)

You can also add meeting-specific prep to `context/current_meeting.md` and extra facts to `context/facts.md`.

---

## Running the app

```bash
cd /path/to/Assistant
source .venv/bin/activate
python main.py
```

A transparent overlay appears on screen:
- **Green status dot** at the top shows current state (listening, transcribing, thinking)
- **Response area** in the middle — scrollable, shows the retrieved answer
- **Text input** at the bottom — type a question manually and press Enter

Drag the overlay by clicking anywhere on the status bar area. It stays on top of Zoom/Meet/Teams.

---

## How it works during a call

### Audio mode (automatic)
1. The interviewer asks a question
2. App detects they stopped talking (0.7s of silence)
3. Filters out your voice using the voice sample
4. Whisper transcribes the interviewer's question
5. Retriever finds the closest Q in your library by embedding similarity
6. GPT-5.4-nano streams the pre-written answer (or composes one from context if no match)
7. Answer appears in the overlay

### Text mode (manual fallback)
If the audio didn't pick something up, or you want to look up a question:
1. Click the text input at the bottom of the overlay
2. Type the question (or keywords from it)
3. Press Enter
4. Same retriever → LLM pipeline, answer streams in the overlay

---

## Before each interview

1. Switch audio output to the **Multi-Output Device** (System Settings → Sound)
2. Update `context/current_meeting.md` with any meeting-specific prep
3. Run `python main.py`
4. Position the overlay where you can glance at it during the call
5. Start the call

After the interview, switch your audio output back to normal speakers.

---

## Tuning (if needed)

| What to change | Where | Default | Notes |
|---|---|---|---|
| Silence before endpoint | `audio_capture.py` → `SILENCE_THRESHOLD` | 0.7s | Increase if interviewer gets cut off mid-thought |
| Speculative trigger | `audio_capture.py` → `SPECULATIVE_THRESHOLD` | 0.3s | Lower = faster perceived latency |
| Voice filter sensitivity | `speaker_filter.py` → `threshold` | 0.4 | Lower if interviewer gets dropped, raise if your voice leaks |
| Whisper model | `main.py` → `model_size` | small.en | Use medium.en for better accuracy, tiny.en for speed |
| Number of context chunks | `retriever.py` → `top_k` | 4 | More = richer context, slower |
| LLM model | `main.py` → `model` | gpt-5.4-nano | Change if you want a different model |
| Overlay size | `overlay.py` → `self.resize()` | 540x400 | Adjust to your screen |

---

## Troubleshooting

**"No loopback device" in status bar**
- BlackHole isn't installed, or the app can't find it
- Run `brew install blackhole-2ch` and restart the app

**"No voice sample" in status bar**
- `my_voice.wav` is missing from the project folder
- Run `python record_voice.py` to create it

**Overlay not staying on top**
- Some fullscreen apps override always-on-top
- Use your video call in windowed mode, not fullscreen

**Interviewer's voice not being detected**
- Make sure your audio output is set to the Multi-Output Device
- Check that BlackHole 2ch is checked in the Multi-Output Device config

**Your voice leaking through (app responding to you)**
- Raise the threshold in `speaker_filter.py` (try 0.5 or 0.6)
- Re-record `my_voice.wav` in a quieter environment

**Answers seem wrong or generic**
- The retriever may not be finding the right Q&A pair
- Try typing the question manually with clearer keywords
- Check that `context/qa_library.md` has the relevant Q&A

**App crashes on startup**
- Make sure the venv is activated: `source .venv/bin/activate`
- Make sure `.env` has a valid `OPENAI_API_KEY`
- Run `pip install -r requirements.txt` to verify all deps are installed
