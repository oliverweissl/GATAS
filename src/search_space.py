"""GATAS search space: low-rank additive perturbation of the StyleTTS2 text embedding and style vectors of one sentence."""
import math

import torch
import torchaudio
from torch import Tensor

from .data.dataclass import AudioEmbeddingData

RANK_TEXT, RANK_STYLE = 8, 16  # directions of the text embedding and of each style vector
STYLE_SAMPLES = 48  # style vectors sampled for the same text to estimate the style directions
PROBE_FACTOR = 3  # Jacobian basis: the probed PCA subspace is this many times larger than the kept rank
PROBE_PHONEMES = 8  # Jacobian basis: phonemes probed for the text directions
ADAPTIVE_SCALE = (0.5, 4.0)


def pca_basis(x: Tensor, rank: int, center: bool) -> Tensor:
    """Top principal directions of the rows of x [N, D], scaled by their standard deviation: [rank, D]."""
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
    return vh[:rank] * (s[:rank, None] / max(x.shape[0] - 1, 1) ** 0.5)


def dct_basis(n: int, k: int) -> Tensor:
    """First k orthonormal DCT-II cosines over n positions, scaled by sqrt(n / k) to keep the per-position variance: [n, k]."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.arange(k, dtype=torch.float32)[None, :]
    d = math.sqrt(2.0 / n) * torch.cos(math.pi * (2 * pos + 1) * freq / (2 * n))
    d[:, 0] = math.sqrt(1.0 / n)
    return d * math.sqrt(n / k)


class SearchSpace:
    """
    Maps genomes in [0, 1]^n_genes to embeddings; 0.5 is the unperturbed sentence. The genes are the coefficients of the
    text directions, of the acoustic and prosodic style directions, and (adaptive scale) the perturbation scale:
    a coefficient moves up to `scale` standard deviations along its direction.

    basis:    "pca": directions of largest variance, from the phoneme embeddings of the sentence and from style vectors
              sampled for it. "jacobian": the same subspace rotated to the directions that change the audio most, measured
              by finite differences of the TTS output (log-mel). This queries only the TTS, not the ASR model.
    text_dct: number of DCT components along the phoneme axis that parametrize the text coefficients, so that neighbouring
              phonemes move coherently. 0: independent coefficients per phoneme.
    scale:    fixed scale, or None to search it within ADAPTIVE_SCALE.
    """

    def __init__(self, tts, tokens: Tensor, reference: AudioEmbeddingData, basis: str = "jacobian", text_dct: int = 8, scale: float = None):
        self.tts, self.reference, self.fixed_scale = tts, reference, scale
        styles = tts.embed(tokens.expand(STYLE_SAMPLES, -1), torch.randn(STYLE_SAMPLES, 1, 256, device=tokens.device))
        factor = PROBE_FACTOR if basis == "jacobian" else 1
        rank_style = min(factor * RANK_STYLE, STYLE_SAMPLES - 1)
        self.text = pca_basis(reference.h_text[0].T, factor * RANK_TEXT, center=False)
        self.acoustic = pca_basis(styles.style_vector_acoustic, rank_style, center=True)
        self.prosodic = pca_basis(styles.style_vector_prosodic, rank_style, center=True)
        if basis == "jacobian":
            self._rotate_to_audible_directions()

        n_phonemes = reference.h_text.shape[-1]
        self.dct = dct_basis(n_phonemes, text_dct).to(tokens.device) if 0 < text_dct < n_phonemes else None
        self.sizes = [(n_phonemes if self.dct is None else text_dct) * len(self.text), len(self.acoustic), len(self.prosodic)]
        self.n_genes = sum(self.sizes) + (scale is None)

    def scale(self, genomes: Tensor):
        low, high = ADAPTIVE_SCALE
        return low + (high - low) * genomes[..., -1:] if self.fixed_scale is None else self.fixed_scale

    def synthesize(self, genomes: Tensor) -> Tensor:
        """Genomes [batch, n_genes] -> audio [batch, samples]."""
        coefficients = (2.0 * genomes[:, :sum(self.sizes)] - 1.0) * self.scale(genomes)
        text, acoustic, prosodic = coefficients.split(self.sizes, dim=1)
        text = text.reshape(len(genomes), -1, len(self.text))  # [batch, phonemes or DCT components, directions]
        if self.dct is not None:
            text = torch.einsum("pk,bkr->bpr", self.dct, text)
        return self._synthesize(self.reference.h_text + (text @ self.text).transpose(1, 2),
                                self.reference.style_vector_acoustic + acoustic @ self.acoustic,
                                self.reference.style_vector_prosodic + prosodic @ self.prosodic)

    def _synthesize(self, h_text: Tensor, acoustic: Tensor, prosodic: Tensor) -> Tensor:
        ref, batch = self.reference, len(h_text)
        return self.tts.synthesize(AudioEmbeddingData(ref.input_length.expand(batch), ref.text_mask.expand(batch, -1),
                                                      ref.h_bert.expand(batch, -1, -1), h_text, acoustic, prosodic))

    # -- Jacobian basis ----------------------------------------------------------------------------------------------

    def _rotate_to_audible_directions(self) -> None:
        ref = self.reference
        h_text, acoustic, prosodic = ref.h_text, ref.style_vector_acoustic, ref.style_vector_prosodic
        to_mel = torchaudio.transforms.MelSpectrogram(16_000, n_fft=400, hop_length=160, n_mels=80).to(h_text.device)

        def log_mels(h_text, acoustic, prosodic) -> list:
            mels = []
            for batch in zip(h_text.split(32), acoustic.split(32), prosodic.split(32)):
                mels += list(torch.log(to_mel(self._synthesize(*batch).float()).clamp(min=1e-5)))
            return mels

        unperturbed = log_mels(h_text, acoustic, prosodic)[0]

        def rotate(basis, mels, rank) -> Tensor:
            """Top eigenvectors of the Gram matrix of the log-mel responses to a unit step along every direction of the basis."""
            frames = max(m.shape[1] for m in [unperturbed, *mels])

            def pad(m):
                return torch.nn.functional.pad(m, (0, frames - m.shape[1]), value=math.log(1e-5))
            responses = (torch.stack([pad(m) for m in mels]) - pad(unperturbed)).flatten(1).unflatten(0, (-1, len(basis)))
            gram = torch.einsum("gkd,gld->kl", responses, responses)
            vectors = torch.linalg.eigh(gram.double())[1]
            return vectors[:, -rank:].flip(1).T.float() @ basis

        # text: perturb a few phonemes, one at a time; style: perturb each vector
        k, n_phonemes = len(self.text), h_text.shape[-1]
        positions = torch.linspace(0, n_phonemes - 1, min(PROBE_PHONEMES, n_phonemes)).round().long().unique()
        batch = h_text.repeat(len(positions) * k, 1, 1)
        for i, position in enumerate(positions):
            batch[i * k:(i + 1) * k, :, position] += self.text
        text = rotate(self.text, log_mels(batch, acoustic.expand(len(batch), -1), prosodic.expand(len(batch), -1)), RANK_TEXT)
        k = len(self.acoustic)
        acoustic_basis = rotate(self.acoustic, log_mels(h_text.expand(k, -1, -1), acoustic + self.acoustic, prosodic.expand(k, -1)), RANK_STYLE)
        k = len(self.prosodic)
        prosodic_basis = rotate(self.prosodic, log_mels(h_text.expand(k, -1, -1), acoustic.expand(k, -1), prosodic + self.prosodic), RANK_STYLE)
        self.text, self.acoustic, self.prosodic = text, acoustic_basis, prosodic_basis
