"""StyleTTS2 (LJSpeech): text -> embeddings (the GATAS search space) -> 16 kHz audio."""
import nltk
import phonemizer
import torch
import torchaudio.functional as taf
from nltk.tokenize import word_tokenize
from torch import Tensor
from transformers import AlbertConfig, AlbertModel

from ..data.dataclass import AudioEmbeddingData
from .diffusion import StyleDiffusion
from .layers import SAMPLE_RATE as NATIVE_SAMPLE_RATE, Decoder, ProsodyPredictor, TextEncoder

CHECKPOINT = "checkpoints/STT2.pth"
SAMPLE_RATE = 16_000
STYLE_DIM, HIDDEN_DIM, BERT_DIM = 128, 512, 768
DIFFUSION_STEPS = 5

SYMBOLS = (["$"] + list(';:,.!?¡¿—…"«»"" ') + list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
           + list("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"))
TOKEN_IDS = {symbol: i for i, symbol in enumerate(SYMBOLS)}


class StyleTTS2:

    def __init__(self, device: str):
        nltk.download("punkt_tab", quiet=True)
        self.device = device
        self.phonemizer = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)

        self.bert = AlbertModel(AlbertConfig(vocab_size=len(SYMBOLS), hidden_size=BERT_DIM, num_attention_heads=12,
                                             intermediate_size=2048, max_position_embeddings=512, num_hidden_layers=12))
        self.bert_encoder = torch.nn.Linear(BERT_DIM, HIDDEN_DIM)
        self.text_encoder = TextEncoder(HIDDEN_DIM, kernel_size=5, depth=3, n_symbols=len(SYMBOLS))
        self.predictor = ProsodyPredictor(STYLE_DIM, HIDDEN_DIM, n_layers=3, max_dur=50)
        self.decoder = Decoder(HIDDEN_DIM, STYLE_DIM)
        self.diffusion = StyleDiffusion(channels=2 * STYLE_DIM, context_features=BERT_DIM)

        weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["net"]
        for name in ("bert", "bert_encoder", "text_encoder", "predictor", "decoder", "diffusion"):
            prefix = "module.diffusion.net." if name == "diffusion" else "module."
            state = {k[len(prefix):]: v for k, v in weights[name].items() if k.startswith(prefix)}
            module = getattr(self, name)
            missing = module.load_state_dict(state, strict=False).missing_keys
            assert not missing, f"{CHECKPOINT} lacks weights of {name}: {missing}"
            module.to(device).eval()

    def tokenize(self, text: str) -> Tensor:
        """Text -> phoneme token IDs [1, phonemes]."""
        phonemes = self.phonemizer.phonemize([text.strip().replace('"', "")])[0]
        ids = [TOKEN_IDS[c] for c in " ".join(word_tokenize(phonemes)) if c in TOKEN_IDS]
        return torch.tensor([[0] + ids], device=self.device)

    @torch.no_grad()
    def embed(self, tokens: Tensor, noise: Tensor) -> AudioEmbeddingData:
        """Embeddings of a batch of equally long token sequences; noise [batch, 1, 256] determines the sampled style."""
        batch, length = tokens.shape
        lengths = torch.full((batch,), length, device=self.device)
        mask = torch.zeros(batch, length, dtype=torch.bool, device=self.device)  # True: padding
        bert = self.bert(tokens, attention_mask=(~mask).int()).last_hidden_state
        style = self.diffusion.sample(noise.expand(batch, -1, -1), bert, DIFFUSION_STEPS).squeeze(1)
        return AudioEmbeddingData(
            input_length=lengths, text_mask=mask,
            h_bert=self.bert_encoder(bert).transpose(1, 2), h_text=self.text_encoder(tokens, lengths, mask),
            style_vector_acoustic=style[:, STYLE_DIM:], style_vector_prosodic=style[:, :STYLE_DIM])

    def _alignment(self, prosody: Tensor) -> Tensor:
        """Predicted phoneme durations as a binary alignment matrix [batch, phonemes, frames]."""
        durations = self.predictor.duration_proj(self.predictor.lstm(prosody)[0])
        durations = torch.sigmoid(durations).sum(dim=-1).round().clamp(min=1).long()
        durations[:, -1] += 5  # padding after the last phoneme
        ends = durations.cumsum(dim=1)[..., None]
        frames = torch.arange(int(ends.max()), device=self.device)
        return ((frames >= ends - durations[..., None]) & (frames < ends)).float()

    @torch.no_grad()
    def synthesize(self, e: AudioEmbeddingData) -> Tensor:
        """Embeddings -> 16 kHz audio [batch, samples]."""
        prosody = self.predictor.text_encoder(e.h_bert, e.style_vector_acoustic, e.input_length, e.text_mask)
        alignment = self._alignment(prosody)
        f0, energy = self.predictor.pitch_and_energy(prosody.transpose(1, 2) @ alignment, e.style_vector_acoustic)
        audio = self.decoder(e.h_text @ alignment, f0, energy, e.style_vector_prosodic)
        return taf.resample(audio, NATIVE_SAMPLE_RATE, SAMPLE_RATE)
