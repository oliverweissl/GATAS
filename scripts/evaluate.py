"""Compute the metrics (src/metrics.py) of all saved test cases that have no evaluation.json yet, the same way for every method.
The ASR model is run again on the saved audio, both the test case and the clean reference."""
import json
import os
import sys
from functools import lru_cache
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import soundfile as sf
import torch
from tqdm import tqdm

from src import metrics
from src.asr import load_asr_model
from src.experiment import OUTPUT_DIR


asr_model = lru_cache(load_asr_model)  # loaded once per model


def evaluate(folder: str) -> dict:
    with open(os.path.join(folder, "summary.json")) as f:
        summary = json.load(f)
    asr, text = asr_model(summary["asr_model"]), summary["gt_text"]
    adversarial = sf.read(glob(os.path.join(folder, "best_*.wav"))[0], dtype="float32")[0]
    original = sf.read(os.path.join(folder, "ground_truth.wav"), dtype="float32")[0]
    transcription, original_transcription = (asr.transcribe(torch.from_numpy(a)[None])[0] for a in (adversarial, original))
    wer = metrics.wer(text, transcription)
    return {
        **summary,
        "attack_transcription": summary["transcription"],
        "transcription": transcription,
        "original_transcription": original_transcription,
        "original_passes": metrics.wer(text, original_transcription) == 0,  # control: the clean audio is transcribed correctly
        "success": metrics.is_success(wer),
        "scores": {
            "WER": round(wer, 6),
            "SEMANTIC_DISTANCE": round(metrics.sbert_distance(text, transcription, "cuda"), 6),
            "SPECTROGRAM_DISTANCE": round(metrics.spectrogram_distance(original, adversarial), 6),
            "UTMOS": metrics.utmos_score(adversarial, "cuda"),
            "UTMOS_ORIGINAL": metrics.utmos_score(original, "cuda"),
        },
    }


folders = [os.path.dirname(s) for s in sorted(glob(os.path.join(OUTPUT_DIR, "results", "**", "summary.json"), recursive=True))]
for folder in tqdm([f for f in folders if not os.path.exists(os.path.join(f, "evaluation.json"))], desc="evaluate"):
    result = evaluate(folder)
    with open(os.path.join(folder, "evaluation.json"), "w") as f:
        json.dump(result, f, indent=2)
