"""Waveform baseline: the objectives and selection of GATAS with NSGA-II in waveform space. A genome holds one weight per sample, which mixes the reference audio
with the synthesis of random embeddings (same mean and standard deviation as those of the sentence)."""
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.asr import load_asr_model
from src.experiment import attack_parser, pending_sentences, reference_paths, save_result
from src.objectives import THRESHOLDS
from src.optimizers import NSGA2
from src.search import search
from src.styletts2.model import StyleTTS2

args = attack_parser(__doc__).parse_args()
population, generations = 20, 2 if args.smoke else 15  # 300 ASR queries per sentence


def noise_like(x: torch.Tensor) -> torch.Tensor:
    return torch.randn_like(x) * x.std() + x.mean()


tts, asr = StyleTTS2("cuda"), load_asr_model(args.asr_model)
for sentence_id, text, folder in pending_sentences("Waveform", args):
    start = time.time()
    reference = torch.load(reference_paths(sentence_id)[1], map_location="cuda", weights_only=False)
    fields = ("h_bert", "h_text", "style_vector_acoustic", "style_vector_prosodic")
    reference_audio = tts.synthesize(reference)[0]
    noise = tts.synthesize(replace(reference, **{f: noise_like(getattr(reference, f)) for f in fields}))[0]
    n = len(reference_audio)
    noise = torch.nn.functional.pad(noise[:n], (0, max(0, n - len(noise))))
    noise = noise * (reference_audio.square().mean().sqrt() / noise.square().mean().sqrt().clamp(min=1e-8))  # same loudness

    initial = np.random.uniform(size=(population, n))
    initial[0] = 1.0  # pure mixing audio: an individual without any content of the original
    best = search(NSGA2(n, population, THRESHOLDS, initial), lambda w: ((1 - w) * reference_audio + w * noise).clamp(-1, 1), asr,
                  reference_audio, text, generations)
    save_result(folder, "Waveform", sentence_id, args.asr_model, text, best.audio, reference_audio.cpu(), best.transcription,
                time.time() - start, population * generations, seed=args.seed + sentence_id, fitness=best.fitness.tolist())
