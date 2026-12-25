"""PGD baseline: untargeted white-box attack on whisper-tiny. Runs in the pgd environment."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import soundfile as sf
import torch

from src.asr import SAMPLE_RATE, load_asr_model
from src.baselines import pgd
from src.experiment import attack_parser, pending_sentences, reference_paths, save_result

args = attack_parser(__doc__).parse_args()
if args.asr_model != "whisper-tiny":
    sys.exit("PGD needs the gradients of the model and supports whisper-tiny only")
if args.smoke:
    pgd.NB_ITER = 5

asr = load_asr_model(args.asr_model)
for sentence_id, text, folder in pending_sentences("PGD", args):
    reference, seed = reference_paths(sentence_id)[0], args.seed + sentence_id
    with tempfile.TemporaryDirectory(prefix="pgd_") as work_dir:
        start = time.time()  # the attack runs in a subprocess, so this includes loading Whisper
        path = pgd.attack(work_dir, reference, text, seed)
        elapsed = time.time() - start
        audio, sample_rate = sf.read(path, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    save_result(folder, "PGD", sentence_id, args.asr_model, text, audio, sf.read(reference, dtype="float32")[0],
                asr.transcribe(torch.from_numpy(audio)[None])[0], elapsed, pgd.NB_ITER, seed=seed)
