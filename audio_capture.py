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
