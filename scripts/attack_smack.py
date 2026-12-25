"""SMACK baseline: native targeted attack, or our untargeted adaptation (--untargeted). Runs in the smack_alif environment."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import soundfile as sf

from src.baselines import smack
from src.data.harvard_sentences import HARVARD_SENTENCES
from src.experiment import attack_parser, pending_sentences, reference_paths, save_result

p = attack_parser(__doc__)
p.add_argument("--untargeted", action="store_true")
args = p.parse_args()
method = "SMACK_untargeted" if args.untargeted else "SMACK"
if args.smoke:
    smack.POPULATION_SIZE, smack.GENETIC_ITERATIONS, smack.GRADIENT_ITERATIONS, smack.GRADIENT_K = 4, 1, 1, 2

smack.setup(args.asr_model)
for sentence_id, text, folder in pending_sentences(method, args):
    seed, (reference, _) = args.seed + sentence_id, reference_paths(sentence_id)
    # target of the native attack: another sentence of the dataset
    others = [s for s in HARVARD_SENTENCES if s != text]
    target = None if args.untargeted else random.Random(seed).choice(others)
    start = time.time()
    try:
        audio = smack.attack(reference, text, target)
    except Exception as e:  # SMACK failed before it synthesized a first candidate (later crashes are handled in smack.attack)
        print(f"[{sentence_id}] attack failed: {e!r}")
        continue
    elapsed, queries = time.time() - start, smack.query_count
    save_result(folder, method, sentence_id, args.asr_model, text, audio, sf.read(reference, dtype="float32")[0], smack.transcribe(audio),
                elapsed, queries, clean_reference=smack.clean_reference(reference, text), seed=seed, target_text=target,
                crashed=repr(smack.attack_error) if smack.attack_error else None)
