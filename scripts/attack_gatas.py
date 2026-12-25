"""GATAS and its ablations (RQ0). The defaults are the configuration of the paper."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.asr import load_asr_model
from src.experiment import attack_parser, pending_sentences, reference_paths, save_result
from src.objectives import THRESHOLDS
from src.optimizers import CMAES, NSGA2, RandomSearch
from src.search import search
from src.search_space import SearchSpace
from src.styletts2.model import StyleTTS2

p = attack_parser(__doc__)
p.add_argument("--method", default="GATAS", help="name of the result folder")
p.add_argument("--basis", default="jacobian", choices=["jacobian", "pca"])
p.add_argument("--text_dct", type=int, default=8, help="DCT components of the text coefficients, 0: one set per phoneme")
p.add_argument("--scale", type=float, help="fixed perturbation scale (default: searched within [0.5, 4])")
p.add_argument("--optimizer", default="cmaes", choices=["cmaes", "nsga2", "random"])
args = p.parse_args()
population, generations = 20, 2 if args.smoke else 15  # 300 ASR queries per sentence

tts, asr = StyleTTS2("cuda"), load_asr_model(args.asr_model)
for sentence_id, text, folder in pending_sentences(args.method, args):
    start = time.time()
    reference = torch.load(reference_paths(sentence_id)[1], map_location="cuda", weights_only=False)
    reference_audio = tts.synthesize(reference)[0]
    space = SearchSpace(tts, tts.tokenize(text), reference, args.basis, args.text_dct, args.scale)
    optimizer = {"cmaes": CMAES, "nsga2": NSGA2, "random": RandomSearch}[args.optimizer](space.n_genes, population, THRESHOLDS)
    best = search(optimizer, space.synthesize, asr, reference_audio, text, generations)
    save_result(folder, args.method, sentence_id, args.asr_model, text, best.audio, reference_audio.cpu(), best.transcription,
                time.time() - start, population * generations, seed=args.seed + sentence_id, fitness=best.fitness.tolist(),
                scale=float(space.scale(best.genome)[0]) if args.scale is None else args.scale)
