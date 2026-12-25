"""The search of GATAS and the waveform baseline: optimizer -> audio -> ASR -> fitness, with a Pareto archive."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from . import objectives
from .metrics import is_success, wer


@dataclass
class Candidate:
    genome: np.ndarray
    fitness: np.ndarray  # one value per objective, minimized
    audio: torch.Tensor
    transcription: str


def pareto_front(candidates: list) -> list:
    """Non-dominated candidates; the first one is kept if several have the same fitness."""
    f = np.array([c.fitness for c in candidates])
    first = np.sort(np.unique(f, axis=0, return_index=True)[1])
    f = f[first]
    dominated = ((f[:, None] <= f[None]).all(axis=2) & (f[:, None] < f[None]).any(axis=2)).any(axis=0)
    return [candidates[i] for i, d in zip(first, dominated) if not d]


def select(archive: list, text: str) -> Candidate:
    """The final test case: prefer candidates that are test cases (transcription differs from the text), then those that meet
    both thresholds, then the smallest L3 norm of the threshold-scaled fitness (small and balanced)."""
    archive = [c for c in archive if is_success(wer(text, c.transcription))] or archive
    archive = [c for c in archive if (c.fitness <= objectives.THRESHOLDS).all()] or archive
    return archive[np.argmin([np.linalg.norm(c.fitness / objectives.THRESHOLDS, ord=3) for c in archive])]


def search(optimizer, synthesize: Callable, asr, reference_audio: torch.Tensor, text: str, generations: int) -> Candidate:
    """synthesize: genomes [population, genes] -> 16 kHz audio [population, samples]. The full budget is always used."""
    archive = []
    for generation in range(generations):
        genomes = optimizer.ask()
        audio = synthesize(torch.from_numpy(genomes).float().to(reference_audio.device))
        transcriptions = asr.transcribe(audio)
        fitness = objectives.evaluate(audio, transcriptions, reference_audio, text)
        archive = pareto_front([Candidate(*c) for c in zip(genomes, fitness, audio.cpu(), transcriptions)] + archive)
        optimizer.tell(fitness, archive)
        print(f"  generation {generation + 1}: best PESQ {fitness[:, 0].min():.3f}, best SetOverlap {fitness[:, 1].min():.3f}", flush=True)
    return select(archive, text)
