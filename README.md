# GATAS

GATAS is a black-box test generator for ASR systems. It perturbs the text embedding and the style vectors of a TTS model (StyleTTS2) with
CMA-ES, so that the speech stays natural while the ASR system loses the content of the sentence. This is the replication package of the paper. It
contains GATAS, a waveform-space variant, the baselines SMACK, ALIF and PGD, the human study, and the notebooks that write all tables and figures.

## Quick start

Requirements: Linux x86-64, an NVIDIA GPU with 12 GB of memory, 50 GB of disk space.

```bash
git clone --recurse-submodules <repo-url> gatas && cd gatas
sudo apt-get install git curl unzip build-essential espeak-ng   # no conda needed
./run.sh setup    # environments and model weights, everything stays in this folder
./run.sh smoke    # every method on one sentence with a tiny budget
./run.sh all      # all experiments and the analysis
```

Or with Docker (and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)),
which needs nothing else on the host:

```bash
docker build -t gatas . && mkdir -p checkpoints outputs
gatas() { docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" -v "$PWD/checkpoints:/gatas/checkpoints" \
          -v "$PWD/outputs:/gatas/outputs" -v "$PWD/analysis:/gatas/analysis" gatas "$@"; }
gatas setup && gatas smoke && gatas all
```

## Commands

| Command | Paper | Runtime (1 GPU) |
|---|---|---|
| `./run.sh experiments` | RQ1, RQ2, RQ4: all methods on sentences 1–100 and both ASR models, then the ablation | about 5 days, of which SMACK 4 |
| `./run.sh ablation` | RQ0: one component of GATAS changed at a time, sentences 101–130 | about 3 hours |
| `./run.sh gatas --asr_model wav2vec2-large --start 1 --end 10` | one method (`gatas`, `waveform`, `smack`, `smack_untargeted`, `alif`, `pgd`) | GATAS: 25 s per sentence |
| `./run.sh judge` | RQ4: meaning of the transcriptions, needs an [ollama](https://ollama.com) server with `gemma4:31b` | |
| `./run.sh analysis` | tables and figures in `analysis/_tables` and `analysis/_figures` | minutes, no GPU |

Interrupted runs continue where they stopped. Select a GPU with `CUDA_VISIBLE_DEVICES`. RQ3 (human study) needs no results: its notebook reads
`survey/`.

## Repository

| Path | Content |
|---|---|
| `run.sh`, `Dockerfile`, `scripts/setup.sh`, `envs/` | entry point and installation; three environments, as the baselines need old packages |
| `scripts/` | `generate_references.py` (clean audio), `attack_<method>.py`, `evaluate.py`, `judge_meaning.py` |
| `src/search_space.py` | the search space of GATAS: PCA / Jacobian basis, DCT coefficients, adaptive scale |
| `src/search.py`, `optimizers.py`, `objectives.py` | search loop with Pareto archive and final selection; CMA-ES, random search, NSGA-II; PESQ and SetOverlap |
| `src/styletts2/`, `src/asr.py` | the TTS model (inference only) and the ASR models under test |
| `src/metrics.py` | success criterion and all metrics |
| `src/experiment.py` | command line, seeding, folder layout and result format shared by the attack scripts |
| `src/baselines/`, `third_party/` | adapters around the unmodified code of the baselines (git submodules) |
| `analysis/` | one notebook per research question, shared code in `common.py` |
| `survey/`, `docs/` | data of the human study, and the survey site |

Results: `outputs/results/<method>/harvard/<asr model>/sentence_XXX/` with the test case `best_<method>.wav`, the clean audio `ground_truth.wav`,
`summary.json` (written by the attack) and `evaluation.json` (written by `evaluate.py`, read by the notebooks).

## Experiment settings

- **Sentences:** Harvard sentences 1–100 (evaluation) and 101–130 (ablation). All attacks start from the same StyleTTS2 audio.
- **ASR models:** `whisper-tiny`, `wav2vec2-large` (`facebook/wav2vec2-large-960h-lv60-self`), and `whisper-large-v3-turbo` (GATAS only).
- **Budget:** 300 ASR queries per sentence without early stopping (population 20 x 15 generations; PGD: 300 gradient steps; SMACK: its own settings, about 300).
- **GATAS objectives:** PESQ distance (threshold 0.2) and SetOverlap (0.5). CMA-ES minimizes `max_i f_i / threshold_i`.
- **SMACK** is targeted. `SMACK` is the native attack toward another random sentence, `SMACK_untargeted` our adaptation.
- **ALIF** natively keeps the transcription and distorts the audio. We keep its search space, bound and optimizer, and minimize SetOverlap.
- **PGD** is a white-box attack (SNR 35 dB) and needs the gradients of Whisper.
- **Evaluation:** the ASR model transcribes the saved audio again. A test case is found if the WER to the text is above 0. Sentences whose clean audio
  is already transcribed incorrectly are excluded for all methods. A test case is m-valid if its UTMOS reaches the 2.5th percentile of the clean audio.
- **Seeds:** sentence *i* uses seed `--seed + i`, so results do not depend on the range of sentences that is run. On the same type of GPU (NVIDIA
  L40S), GATAS, SMACK and ALIF reproduce the published audio bit by bit. PGD uses nondeterministic GPU operations. The published runs of the
  waveform baseline did not fix the seed of NSGA-II; new runs do.

An earlier version with a second task (intent matching) is available under the git tag `intent-matching`.
