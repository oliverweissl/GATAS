"""ALIF baseline (ALIF-OTA with an untargeted objective). Runs in the smack_alif environment."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import soundfile as sf

from src.baselines import alif
from src.experiment import attack_parser, pending_sentences, reference_paths, save_result

args = attack_parser(__doc__).parse_args()
if args.smoke:
    alif.EPOCHS = 2

alif.setup(args.asr_model)
for sentence_id, text, folder in pending_sentences("ALIF", args):
    start = time.time()
    audio, clean = alif.attack(text)
    elapsed = time.time() - start
    save_result(folder, "ALIF", sentence_id, args.asr_model, text, audio, sf.read(reference_paths(sentence_id)[0], dtype="float32")[0],
                alif.transcribe(audio), elapsed, alif.query_count, clean_reference=clean, seed=args.seed + sentence_id)
