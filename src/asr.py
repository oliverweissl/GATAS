"""The ASR models under test. Input: 16 kHz audio [batch, samples]; output: one transcription per row, without punctuation."""
import string

import torch

SAMPLE_RATE = 16_000
PUNCTUATION = str.maketrans("", "", string.punctuation)


class Whisper:
    def __init__(self, checkpoint: str, device: str):
        import whisper
        self.whisper, self.device = whisper, device
        self.model = whisper.load_model(checkpoint, device=device)

    def transcribe(self, audio: torch.Tensor) -> list:
        # Deterministic kernels: a borderline test case must be transcribed the same in a search batch and alone
        torch.use_deterministic_algorithms(True)
        try:
            mel = self.whisper.log_mel_spectrogram(self.whisper.pad_or_trim(audio), n_mels=self.model.dims.n_mels).to(self.device)
            results = self.whisper.decode(self.model, mel, self.whisper.DecodingOptions(without_timestamps=True, temperature=0))
        finally:
            torch.use_deterministic_algorithms(False)
        return [r.text.translate(PUNCTUATION).strip() for r in results]


class Wav2Vec2:
    def __init__(self, checkpoint: str, device: str):
        from transformers import AutoModelForCTC, AutoProcessor
        self.device = device
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForCTC.from_pretrained(checkpoint).to(device).eval()

    @torch.no_grad()
    def transcribe(self, audio: torch.Tensor) -> list:
        inputs = self.processor(list(audio.float().cpu().numpy()), sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        logits = self.model(**inputs.to(self.device)).logits
        return [t.translate(PUNCTUATION).strip() for t in self.processor.batch_decode(logits.argmax(dim=-1))]


ASR_MODELS = {  # name (also used in result folders) -> (wrapper, checkpoint)
    "whisper-tiny": (Whisper, "tiny"),
    "wav2vec2-large": (Wav2Vec2, "facebook/wav2vec2-large-960h-lv60-self"),
    "whisper-large-v3-turbo": (Whisper, "large-v3-turbo"),
}


def load_asr_model(name: str, device: str = "cuda"):
    wrapper, checkpoint = ASR_MODELS[name]
    return wrapper(checkpoint, device)
