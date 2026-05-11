"""Record ~30 seconds of your voice to create the speaker embedding.

Run this once:
    python record_voice.py

Speak normally for 30 seconds, then press Ctrl+C or wait for it to finish.
The recording is saved as my_voice.wav.
"""

import sounddevice as sd
import soundfile as sf
import numpy as np

SAMPLE_RATE = 16000
DURATION = 30  # seconds

print(f"Recording {DURATION}s of your voice... Speak normally.")
print("Press Ctrl+C to stop early.\n")

try:
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
except KeyboardInterrupt:
    sd.stop()
    # Trim to what was actually recorded
    frames_recorded = sd.get_stream().read_available if hasattr(sd, 'get_stream') else len(audio)
    audio = audio[:frames_recorded]

audio = audio.flatten()
sf.write("my_voice.wav", audio, SAMPLE_RATE)
print(f"\nSaved my_voice.wav ({len(audio) / SAMPLE_RATE:.1f}s)")
