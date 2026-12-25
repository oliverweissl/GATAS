#!/bin/bash
# Entry point for everything: ./run.sh <command> [options], see the usage text below.
set -euo pipefail
cd "$(dirname "$0")"

usage() { cat <<'TXT'
./run.sh setup         install environments and model weights into this folder
./run.sh smoke         run every method on one sentence with a tiny budget, to check the installation (results: outputs/smoke)
./run.sh all           experiments, judge and analysis

./run.sh experiments   main evaluation (all methods, both ASR models), GATAS on whisper-large-v3-turbo, and the ablation
./run.sh ablation      only the design ablation of GATAS (RQ0, sentences 101-130)
./run.sh judge         LLM verdicts on the transcriptions (RQ4), needs an ollama server with gemma4:31b (OLLAMA_URL)
./run.sh analysis      run the notebooks, which write the tables and figures of the paper to analysis/_tables and analysis/_figures

./run.sh <method> [--asr_model whisper-tiny|wav2vec2-large|whisper-large-v3-turbo] [--start 1] [--end 100] [--seed 0] [--smoke]
                       one method: gatas, waveform, smack, smack_untargeted, alif, pgd (whisper-tiny only)
./run.sh evaluate      compute the metrics of new results (all commands above already do this)

Interrupted runs continue where they stopped: sentences with a result are skipped. Select a GPU with CUDA_VISIBLE_DEVICES.
TXT
}

# All downloaded models are kept in checkpoints/
export HF_HOME=${HF_HOME:-$PWD/checkpoints/huggingface} XDG_CACHE_HOME=$PWD/checkpoints/cache NLTK_DATA=$PWD/checkpoints/nltk_data
export OUTPUT_DIR=${OUTPUT_DIR:-$PWD/outputs} PYTHONWARNINGS=ignore

python() {  # $1: environment
    local env=$1; shift
    [ -x ".venvs/$env/bin/python" ] || { echo "Environment $env is missing, run ./run.sh setup first" >&2; exit 1; }
    ".venvs/$env/bin/python" "$@"
}
evaluate() { python gatas scripts/evaluate.py; }

method() {  # $1: method, then options of the attack script
    local name=$1; shift
    python gatas scripts/generate_references.py "$@"
    case $name in
        gatas)            python gatas scripts/attack_gatas.py "$@" ;;
        waveform)         python gatas scripts/attack_waveform.py "$@" ;;
        smack)            python smack_alif scripts/attack_smack.py "$@" ;;
        smack_untargeted) python smack_alif scripts/attack_smack.py --untargeted "$@" ;;
        alif)             python smack_alif scripts/attack_alif.py "$@" ;;
        pgd)              python pgd scripts/attack_pgd.py "$@" ;;
    esac
}

ablation() {  # each configuration changes one component of GATAS, with CMA-ES and with NSGA-II
    local model optimizer
    for model in whisper-tiny wav2vec2-large; do
        set -- --start 101 --end 130 --asr_model $model
        for optimizer in "" _nsga2; do
            set -- "${@:1:6}" ${optimizer:+--optimizer nsga2}
            method gatas "$@" --method ABL${optimizer:-_full}
            method gatas "$@" --method ABL${optimizer}_pca --basis pca
            method gatas "$@" --method ABL${optimizer}_free --text_dct 0
            method gatas "$@" --method ABL${optimizer}_fixed1 --scale 1
            method gatas "$@" --method ABL${optimizer}_fixed2 --scale 2
        done
        set -- "${@:1:6}"
        method gatas "$@" --method ABL_random --optimizer random
    done
    evaluate
}

experiments() {
    local model name
    for model in whisper-tiny wav2vec2-large; do
        for name in gatas waveform smack smack_untargeted alif; do method $name --asr_model $model; done
    done
    method pgd
    method gatas --asr_model whisper-large-v3-turbo
    evaluate
    ablation
}

smoke() {
    local name
    export OUTPUT_DIR=$OUTPUT_DIR/smoke
    rm -rf "$OUTPUT_DIR"
    for name in gatas waveform smack smack_untargeted alif pgd; do method $name --smoke --end 1; done
    method gatas --smoke --end 1 --asr_model wav2vec2-large
    evaluate
    [ "$(find "$OUTPUT_DIR" -name evaluation.json | wc -l)" = 7 ] || { echo "Smoke test failed: results are missing in $OUTPUT_DIR"; exit 1; }
    echo "Smoke test passed: all methods work."
}

analysis() {
    local notebook
    for notebook in analysis/RQ*.ipynb; do python gatas -m nbconvert --to notebook --execute --inplace "$notebook"; done
}

command=${1:-help}; shift || true
case $command in
    setup) scripts/setup.sh ;;
    smoke | ablation | experiments | evaluate | analysis) $command ;;
    judge) python gatas scripts/judge_meaning.py ;;
    all) experiments; python gatas scripts/judge_meaning.py; analysis ;;
    gatas | waveform | smack | smack_untargeted | alif | pgd) method "$command" "$@"; evaluate ;;
    *) usage ;;
esac
