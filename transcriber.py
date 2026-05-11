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
