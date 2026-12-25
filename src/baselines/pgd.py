"""
Adapter around the unmodified whisper_attack code (git submodule third_party/whisper_attack,
https://github.com/RaphaelOlivier/whisper_attack), which runs the robust_speech PGD attack on Whisper.

whisper_attack reads a SpeechBrain-style CSV (ID, duration, wav, wrd) and writes adversarial audio to
save_audio_path. It runs as a subprocess from the submodule directory in the pgd environment (envs/pgd.txt).
"""
import os
import csv
import sys
import subprocess

import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WHISPER_ATTACK_DIR = os.path.join(REPO_ROOT, "third_party", "whisper_attack")

ATTACK_CONFIG = "attack_configs/whisper/pgd.yaml"  # attacks whisper-tiny (model_label in the config)
NB_ITER = 300  # matched query budget of all methods (300)
SNR = 35  # dB


def attack(work_dir: str, reference_audio: str, text: str, seed: int) -> str:
    """Attack one utterance. Returns the path of the adversarial audio inside work_dir."""
    os.makedirs(os.path.join(work_dir, "csv"))
    with open(os.path.join(work_dir, "csv", "harvard.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["ID", "duration", "wav", "wrd"],
                                 ["utterance", f"{sf.info(reference_audio).duration:.3f}", os.path.abspath(reference_audio), text.upper()]])
    subprocess.run([
        sys.executable, "-W", "ignore", "run_attack.py", ATTACK_CONFIG,
        f"--root={work_dir}", f"--data_folder={work_dir}", "--data_csv_name=harvard", "--test_splits=[harvard]", "--skip_prep=True",
        f"--nb_iter={NB_ITER}", f"--snr={SNR}", f"--seed={seed}", "--attack_name=pgd_harvard", "--load_audio=False",
        f"--save_audio_path={work_dir}/audio", "--device=cuda:0",
    ], cwd=WHISPER_ATTACK_DIR, check=True)
    return os.path.join(work_dir, "audio", "utterance_adv.wav")
