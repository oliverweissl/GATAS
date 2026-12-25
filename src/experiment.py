"""What all attack scripts share: command line, seeding, folder layout and the result format.

  outputs/references/harvard/sentence_XXX/reference.{wav,pt}   clean audio and its StyleTTS2 embeddings
  outputs/results/<method>/harvard/<asr model>*/sentence_XXX/  best_<method>.wav, ground_truth.wav, summary.json, evaluation.json
"""
import argparse
import json
import os
import random
from glob import glob

import numpy as np
import soundfile as sf
import torch

from .asr import ASR_MODELS, SAMPLE_RATE
from .data.harvard_sentences import HARVARD_SENTENCES

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by the deterministic Whisper decoding

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--start", type=int, default=1, help="first Harvard sentence (1-based)")
    p.add_argument("--end", type=int, default=100, help="last Harvard sentence (inclusive)")
    p.add_argument("--seed", type=int, default=0, help="base seed; sentence i uses seed + i")
    return p


def attack_parser(description: str) -> argparse.ArgumentParser:
    p = parser(description)
    p.add_argument("--asr_model", default="whisper-tiny", choices=list(ASR_MODELS))
    p.add_argument("--smoke", action="store_true", help="tiny search budget, only to check that everything runs")
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reference_paths(sentence_id: int) -> tuple:
    folder = os.path.join(OUTPUT_DIR, "references", "harvard", f"sentence_{sentence_id:03d}")
    return os.path.join(folder, "reference.wav"), os.path.join(folder, "reference.pt")


def results_dir(method: str, asr_model: str) -> str:
    """Folder of the experiment: the latest existing one, so that an interrupted run continues where it stopped."""
    parent = os.path.join(OUTPUT_DIR, "results", method, "harvard")
    existing = sorted(glob(os.path.join(parent, f"{asr_model}*")))
    return existing[-1] if existing else os.path.join(parent, asr_model)


def pending_sentences(method: str, args, asr_model: str = None):
    """Yield (sentence_id, text, result folder) of every sentence without a result, seeded per sentence."""
    base = results_dir(method, asr_model or args.asr_model)
    print(f"{method}: sentences {args.start}-{args.end} -> {base}")
    for sentence_id in range(args.start, args.end + 1):
        folder = os.path.join(base, f"sentence_{sentence_id:03d}")
        if glob(os.path.join(folder, "**", "*summary.json"), recursive=True):
            print(f"[{sentence_id}] already done")
            continue
        text = HARVARD_SENTENCES[sentence_id - 1]
        print(f"[{sentence_id}] {text}", flush=True)
        set_seed(args.seed + sentence_id)
        yield sentence_id, text, folder


def save_result(folder: str, method: str, sentence_id: int, asr_model: str, gt_text: str, audio, gt_audio, transcription: str,
                elapsed_seconds: float, queries: int, clean_reference=None, **details) -> None:
    """Write one test case. All metrics are computed later from these files by scripts/evaluate.py.

    elapsed_seconds: wall clock from attack start until the audio exists. queries: number of queries to the ASR model.
    clean_reference: unperturbed synthesis of a method with its own TTS (SMACK, ALIF). details: method-specific values.
    """
    os.makedirs(folder, exist_ok=True)
    for name, samples in ((f"best_{method.lower()}", audio), ("ground_truth", gt_audio), ("clean_reference", clean_reference)):
        if samples is not None:
            sf.write(os.path.join(folder, f"{name}.wav"), np.asarray(samples, dtype=np.float32).squeeze(), SAMPLE_RATE)
    summary = {"method": method, "sentence_id": sentence_id, "asr_model": asr_model, "gt_text": gt_text, "transcription": transcription,
               "elapsed_seconds": round(elapsed_seconds, 2), "queries": queries, **details}
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{sentence_id}] {transcription!r} ({elapsed_seconds:.0f} s, {queries} queries)", flush=True)
