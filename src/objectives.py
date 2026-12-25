"""Search objectives of GATAS and the waveform baseline, both in [0, 1] and minimized."""
import numpy as np

from .metrics import pesq_fitness, set_overlap

THRESHOLDS = np.array([0.2, 0.5])  # PESQ, SetOverlap: a candidate below both is a natural test case


def evaluate(audio, transcriptions: list, reference_audio, text: str) -> np.ndarray:
    """Fitness [candidates, 2]: PESQ distance to the reference audio, share of its content words that are still recognized."""
    reference = reference_audio.cpu().numpy()
    return np.array([[pesq_fitness(reference, a), set_overlap(text, t)] for a, t in zip(audio.cpu().numpy(), transcriptions)])
