"""Synthesize the clean reference audio of every sentence with StyleTTS2. All attacks start from these files."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import soundfile as sf
import torch

from src.asr import SAMPLE_RATE
from src.data.harvard_sentences import HARVARD_SENTENCES
from src.experiment import parser, reference_paths, set_seed
from src.styletts2.model import StyleTTS2

args, _ = parser(__doc__).parse_known_args()  # ignores the options of the attack scripts
missing = [i for i in range(args.start, args.end + 1) if not all(map(os.path.exists, reference_paths(i)))]
print(f"references: {len(missing)} to generate")
tts = StyleTTS2("cuda") if missing else None
for sentence_id in missing:
    wav, embedding = reference_paths(sentence_id)
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    set_seed(args.seed + sentence_id)
    reference = tts.embed(tts.tokenize(HARVARD_SENTENCES[sentence_id - 1]), torch.randn(1, 1, 256).to("cuda"))
    sf.write(wav, tts.synthesize(reference)[0].cpu().numpy(), SAMPLE_RATE)
    torch.save(reference, embedding)
    print(f"[{sentence_id}] {wav}", flush=True)
