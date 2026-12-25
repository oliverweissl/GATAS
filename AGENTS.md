# Guide for coding agents

`./run.sh` is the entry point for everything, `./run.sh help` lists the commands. Run it from the root of the repository.

## Setup

1. **Check the machine:** Linux x86-64, `nvidia-smi` shows a GPU with about 12 GB of free memory, `df -h .` shows about 50 GB of free space. If other
   processes use the GPU, pick one with enough free memory via `CUDA_VISIBLE_DEVICES=<n>` and do not stop them.
2. **Submodules:** if `third_party/SMACK` is empty, run `git submodule update --init`.
3. **System packages:** `git curl unzip g++ espeak-ng` must be available. If one is missing, ask the user before running
   `sudo apt-get install git curl unzip build-essential espeak-ng`. Without root access, use Docker (see README).
4. **Install:** `./run.sh setup`. It takes 5 to 30 minutes, depending on the connection, so run it in the background. It creates three Python
   environments in `.venvs/` and downloads the model weights to `checkpoints/`. It is safe to rerun and skips finished steps. Do not create conda
   or other environments yourself.
5. **Verify:** `./run.sh smoke`, about 10 minutes. Success: the last line is `Smoke test passed: all methods work.`
6. **Report** the result to the user and point to "Reproduce the paper" in the README. Start `experiments` or `all` (days of GPU time) only if
   the user asks for it.

| Problem | Solution |
|---|---|
| `CUDA out of memory` | another process uses the GPU: choose a different one or wait |
| Google Drive refuses the SMACK download | the user downloads the file in a browser (link in `third_party/SMACK/README.md`); put `LJ.ckpt` and `waveglow_256channels_universal_v5.pt` from it into `checkpoints/` |
| warning about the espeak-ng version | everything runs, but some sentences sound slightly different from the published ones; use Docker for exact results |
| an environment is broken | delete `.venvs/<name>` and rerun `./run.sh setup` |

## Experiment settings

- **Sentences:** Harvard sentences 1–100 (evaluation) and 101–130 (ablation). All attacks start from the same StyleTTS2 audio.
- **ASR models:** `whisper-tiny`, `wav2vec2-large` (`facebook/wav2vec2-large-960h-lv60-self`), and `whisper-large-v3-turbo` (GATAS only).
- **Budget:** 300 ASR queries per sentence without early stopping (population 20 x 15 generations; PGD: 300 gradient steps; SMACK: its own settings,
  about 300).
- **GATAS:** CMA-ES minimizes `max_i f_i / threshold_i` over the PESQ distance (threshold 0.2) and SetOverlap (0.5).
- **SMACK** is targeted. `SMACK` is the native attack toward another random sentence, `SMACK_untargeted` our adaptation.
- **ALIF** natively keeps the transcription and distorts the audio. We keep its search space, bound and optimizer, and minimize SetOverlap.
- **PGD** is a white-box attack (SNR 35 dB) on `whisper-tiny`.
- **Evaluation:** a test case is found if the WER to the text is above 0. Sentences whose clean audio is already transcribed incorrectly are excluded
  for all methods. A test case is m-valid if its UTMOS reaches the 2.5th percentile of the clean audio.

## Reproducibility

- Sentence *i* uses seed `--seed + i`, so results do not depend on the range of sentences.
- In our checks on an NVIDIA L40S, GATAS reproduced the published audio bit by bit. PGD uses nondeterministic GPU operations. The published runs of the
  waveform baseline did not fix the seed of NSGA-II; new runs do.
- Changes to package versions, espeak-ng or `CUBLAS_WORKSPACE_CONFIG` change the audio.

## Code

- Results: `outputs/results/<method>/harvard/<asr model>/sentence_XXX/` with `best_<method>.wav`, `ground_truth.wav`, `summary.json` (written by the
  attack) and `evaluation.json` (written by `scripts/evaluate.py`, read by the notebooks).
- `src/experiment.py` holds the command line, seeding and result format shared by the attack scripts, `analysis/common.py` the code shared by the
  notebooks.
- Code in `third_party/` is unmodified upstream code. Changes belong in the adapters in `src/baselines/`.
- `src/data/dataclass.py` must keep its path, because saved references are pickled with it.
- An earlier version with a second task (intent matching) is available under the git tag `intent-matching`.
