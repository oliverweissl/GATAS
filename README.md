# GATAS

GATAS tests speech recognition (ASR) systems. It generates natural-sounding speech that the ASR system transcribes incorrectly, using only the
transcriptions of the system. This repository contains GATAS, the baselines, the human study, and everything needed to reproduce the paper.

## Setup

You need Linux (x86-64), an NVIDIA GPU with about 12 GB of free memory, and about 50 GB of disk space.

```bash
git clone --recurse-submodules <repo-url> gatas && cd gatas
sudo apt-get install git curl unzip build-essential espeak-ng
./run.sh setup    # installs everything into this folder
./run.sh smoke    # tries every method on one sentence, about 10 minutes
```

The setup worked if the last line is `Smoke test passed: all methods work.`

<details>
<summary><b>With Docker instead</b></summary>

Needs Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone --recurse-submodules <repo-url> gatas && cd gatas
docker build -t gatas . && mkdir -p checkpoints outputs
gatas() { docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" -v "$PWD/checkpoints:/gatas/checkpoints" \
          -v "$PWD/outputs:/gatas/outputs" -v "$PWD/analysis:/gatas/analysis" gatas "$@"; }
gatas setup && gatas smoke
```

In all commands below, write `gatas` instead of `./run.sh`.
</details>

## Let your coding agent do the setup

Paste this into Claude Code, Codex, Cursor or a similar agent:

```text
Clone <repo-url> with its submodules, read AGENTS.md in it, and follow the section "Setup". Ask me before you use sudo.
Finish when the smoke test passes, then tell me how to run the experiments. Do not start the full experiments.
```

## Reproduce the paper

| Command | What it does | Time on one GPU |
|---|---|---|
| `./run.sh gatas --end 10` | GATAS on the first 10 sentences | 5 minutes |
| `./run.sh ablation` | RQ0: design ablation | 3 hours |
| `./run.sh experiments` | RQ0–RQ4: all methods and the ablation | 5 days, 4 of them for SMACK |
| `./run.sh judge` | RQ4: rates the meaning of the transcriptions, needs [ollama](https://ollama.com) with `gemma4:31b` | |
| `./run.sh analysis` | tables and figures of the paper, in `analysis/_tables` and `analysis/_figures` | minutes, no GPU |

- `./run.sh all` runs the experiments, the judge and the analysis. `./run.sh help` lists all commands and options.
- You can stop at any time. The next run continues where the last one stopped.
- To choose a GPU, put `CUDA_VISIBLE_DEVICES=1` in front of a command.
- The human study (RQ3) needs no experiments: open `analysis/RQ3_Validity.ipynb`.

## Where to find what

| Folder | Content |
|---|---|
| `src/` | GATAS (start with `search_space.py` and `search.py`), metrics, and adapters for the baselines |
| `scripts/` | one script per method, evaluation, setup |
| `analysis/` | one notebook per research question |
| `survey/`, `docs/` | data and website of the human study |
| `outputs/` | your results: audio, transcriptions and metrics per sentence |

Experiment settings and notes on reproducibility are in [AGENTS.md](AGENTS.md).
