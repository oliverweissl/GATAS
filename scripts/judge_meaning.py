"""Classify every transcription as preserved / changed / garbled in meaning with a local LLM (needs an ollama server with gemma4:31b).
Verdicts are cached in outputs/semantic_scores.json, so a rerun only scores new transcriptions."""
import json
import os
import sys
import urllib.request
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment import OUTPUT_DIR

LLM = "gemma4:31b"
URL = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
CACHE = os.path.join(OUTPUT_DIR, "semantic_scores.json")
PROMPT = """You compare the output of a speech recognition system with the reference transcript.
Classify the recognised text into exactly one class:
- "preserved": it conveys the same meaning as the reference (ignore capitalisation, punctuation, spelling of numbers, harmless function-word differences).
- "changed": it is a coherent sentence or phrase, but its meaning differs from the reference.
- "garbled": it is not coherent (nonsense words or word salad, a native speaker could not recover a sentence) or empty.

Reference: "{reference}"
Recognised: "{recognised}"

Answer with JSON: {{"verdict": "preserved"|"changed"|"garbled"}}"""
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["preserved", "changed", "garbled"]}}, "required": ["verdict"]}


def judge(reference: str, recognised: str) -> str:
    body = {"model": LLM, "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 200}, "format": SCHEMA,
            "messages": [{"role": "user", "content": PROMPT.format(reference=reference, recognised=recognised)}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(json.load(response)["message"]["content"])["verdict"]


cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
pairs = set()
for path in glob(os.path.join(OUTPUT_DIR, "results", "*", "harvard", "**", "evaluation.json"), recursive=True):
    result = json.load(open(path))
    pairs.add((result["gt_text"], result["transcription"]))
missing = [p for p in sorted(pairs) if f"llm3:{LLM}" not in cache.get(json.dumps(p), {})]
print(f"judge: {len(missing)} of {len(pairs)} transcriptions to classify")
try:
    for pair in missing:
        cache.setdefault(json.dumps(pair), {})[f"llm3:{LLM}"] = judge(*pair)
finally:
    with open(CACHE, "w") as f:
        json.dump(cache, f)
