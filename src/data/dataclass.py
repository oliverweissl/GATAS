from dataclasses import dataclass

import torch


@dataclass
class AudioEmbeddingData:
    """StyleTTS2 embeddings of one sentence (or a batch), pickled in outputs/references/ (keep the module path)."""
    input_length: torch.Tensor  # [batch]
    text_mask: torch.Tensor  # [batch, phonemes], True: padding
    h_bert: torch.Tensor  # [batch, 512, phonemes], prosodic text embedding
    h_text: torch.Tensor  # [batch, 512, phonemes], acoustic text embedding
    style_vector_acoustic: torch.Tensor  # [batch, 128]
    style_vector_prosodic: torch.Tensor  # [batch, 128]
