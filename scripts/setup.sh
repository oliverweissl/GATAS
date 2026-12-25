#!/bin/bash
# Install everything into this folder: Python environments (.venvs/), baseline code (third_party/) and model weights (checkpoints/).
# Needs git, curl, unzip, a C++ compiler and espeak-ng, no root and no conda. Finished steps are skipped, so it can be rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venvs/bin:$PATH"

for tool in git curl unzip g++ espeak-ng; do
    command -v $tool > /dev/null || { echo "Please install $tool (Ubuntu: sudo apt-get install git curl unzip build-essential espeak-ng)"; exit 1; }
done
espeak-ng --version | grep -q " 1\.51" || echo "Warning: the experiments used espeak-ng 1.51 (Ubuntu 22.04 and 24.04). Other versions phonemize some sentences differently."
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/0.14.0/install.sh | UV_UNMANAGED_INSTALL="$PWD/.venvs/bin" sh

# -- environments: pinned packages, everything else as of the date of the experiments ---------------------------------
export UV_EXCLUDE_NEWER=2026-12-25 UV_PYTHON_PREFERENCE=only-managed

environment() {  # $1: name, $2: Python version
    cmp -s "envs/$1.txt" ".venvs/$1/installed.txt" && return
    echo "== environment $1 (takes a few minutes)"
    uv venv --quiet --clear --python "$2" ".venvs/$1"
    uv pip install --quiet --python ".venvs/$1" -r "envs/$1.txt"
    if [ "$1" = pgd ]; then
        uv pip install --quiet --python .venvs/pgd --no-deps --no-build-isolation \
            git+https://github.com/RaphaelOlivier/pyaudlib.git@6c9321550e3e1a74081699a8d0770f986647206c \
            git+https://github.com/RaphaelOlivier/robust_speech.git@4d60c6b99249013bae03620dce2051e10834dca3 \
            git+https://github.com/RaphaelOlivier/speechbrain.git@8810d4c1b17e23de02cf703d79df39cb6e33dd50
    fi
    cp "envs/$1.txt" ".venvs/$1/installed.txt"
}
environment gatas 3.10 & gatas=$!
environment smack_alif 3.9 & smack_alif=$!
environment pgd 3.9 & pgd=$!
wait $gatas && wait $smack_alif && wait $pgd

# -- code of the baselines: git submodules, or the same commits if this folder is not a git clone (download, Docker) ------
baseline() {  # $1: folder, $2: repository, $3: commit
    [ -n "$(ls "third_party/$1" 2> /dev/null)" ] && return
    git init --quiet "third_party/$1"
    git -C "third_party/$1" fetch --quiet --depth 1 "https://github.com/$2.git" "$3"
    git -C "third_party/$1" checkout --quiet FETCH_HEAD
}
if [ -e .git ]; then
    git submodule update --init
else
    baseline SMACK WUSTL-CSPL/SMACK e09a9c99aa41f064a562e5f63dda5ee021e08420
    baseline TASER TASER2023/TASER 1c8657c07969e3a577fe426a2ba1ed18c55fad06
    baseline whisper_attack RaphaelOlivier/whisper_attack 57e4c9a235a8b5618a84a20daff1b9c110c8cc26
fi
[ "${1:-}" = --no-weights ] && exit  # Docker image: the weights are downloaded in the container

# -- model weights (ASR models, UTMOS and Sentence-BERT are downloaded on first use) -----------------------------------
mkdir -p checkpoints
download=$(mktemp -d checkpoints/download.XXXX)
trap 'rm -rf "$download"' EXIT

verify() { echo "$2  $1" | sha256sum --check --quiet; }

if [ ! -f checkpoints/STT2.pth ]; then
    echo "== StyleTTS2 (LJSpeech)"
    curl -Lf -o "$download/STT2.pth" https://huggingface.co/yl4579/StyleTTS2-LJSpeech/resolve/main/Models/LJSpeech/epoch_2nd_00100.pth
    verify "$download/STT2.pth" fead81b4ccee69f296efc5e4ead0973a51cb645ac24195c995977d4a9ee8d780
    mv "$download/STT2.pth" checkpoints/
fi
if [ ! -f checkpoints/LJ.ckpt ] || [ ! -f checkpoints/waveglow_256channels_universal_v5.pt ]; then
    echo "== SMACK (ETTS and WaveGlow)"
    uvx --quiet gdown==5.2.0 12vUxRaIRDaD_prg8F-vpb5oUvWMOPqsl -O "$download/smack.zip"
    unzip -q -j "$download/smack.zip" '*LJ.ckpt' '*waveglow_256channels_universal_v5.pt' -d "$download"
    verify "$download/LJ.ckpt" 91905c40a24fb3f721dc4602cc497b641a12e5c7c0fa83605a0526ae83708a7b
    verify "$download/waveglow_256channels_universal_v5.pt" 7d6b3fb5e29baab08b3f91595ca8984093901bd949f431cee7e146bd8747b011
    mv "$download/LJ.ckpt" "$download/waveglow_256channels_universal_v5.pt" checkpoints/
fi
if [ ! -f checkpoints/tacotron2_statedict.pt ]; then
    echo "== ALIF (Tacotron2)"
    curl -Lf -o "$download/tacotron2.pt" https://api.ngc.nvidia.com/v2/models/nvidia/tacotron2_pyt_ckpt_amp/versions/19.09.0/files/nvidia_tacotron2pyt_fp16_20190427
    .venvs/gatas/bin/python - "$download/tacotron2.pt" "$download/tacotron2_statedict.pt" <<'PY'
import sys, torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)["state_dict"]
torch.save({"state_dict": {k.removeprefix("module."): v for k, v in state.items()}}, sys.argv[2])
PY
    mv "$download/tacotron2_statedict.pt" checkpoints/
fi
echo "Setup complete. Check it with: ./run.sh smoke"
