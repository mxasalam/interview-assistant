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
