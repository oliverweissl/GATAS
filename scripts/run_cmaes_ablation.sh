#!/bin/bash
# CMA-ES ablation (resubmission): starting from the final GATAS configuration (CMA-ES, Jacobian basis, DCT text
# coefficients, adaptive scale), change one component at a time, plus a random-search control in the same latent space.
# Held-out dev sentences (harvard 101-130), separate from the main evaluation (harvard 1-100). Same budget (20 x 15),
# archive and final selection rule for every configuration. One run per configuration (no seed repetition).
# Run from project root, one recognizer per GPU (UTMOS is hardcoded to cuda:0, so pin the GPU via CUDA_VISIBLE_DEVICES):
#   CUDA_VISIBLE_DEVICES=0 GPU=0 ASR_MODEL=whisper-tiny   bash scripts/run_cmaes_ablation.sh
#   CUDA_VISIBLE_DEVICES=1 GPU=0 ASR_MODEL=wav2vec2-large bash scripts/run_cmaes_ablation.sh
# Generate the references once beforehand (START=101 END=130), the two parallel runs then share them.
source scripts/common.sh
START=${ABL_START:-101}
END=${ABL_END:-130}
POP_SIZE=${POP_SIZE:-20}
NUM_GENERATIONS=${NUM_GENERATIONS:-15}

run() {  # $1: method name, remaining: arguments that override the final configuration; ONLY=<name> runs just that one
    name=$1; shift
    [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return
    conda run --no-capture-output -n gatas python scripts/adversarial_gatas.py \
        --dataset $DATASET --start $START --end $END \
        --loop_count 1 --num_generations $NUM_GENERATIONS --pop_size $POP_SIZE --batch_size $POP_SIZE \
        --objectives "PESQ=0.2, SET_OVERLAP=0.5" --mode NOISE_UNTARGETED \
        --method_name $name --seed $SEED --gpu $GPU --asr_model $ASR_MODEL "$@"
    evaluate $name
}

FINAL="--basis jacobian --text_dct 8 --algorithm cmaes"
run ABL_full   $FINAL --iv_scalar 4 --adaptive_scale                                  # final GATAS
run ABL_pca    --basis pca --text_dct 8 --algorithm cmaes --iv_scalar 4 --adaptive_scale   # Jacobian -> PCA directions
run ABL_free   --basis jacobian --text_dct 0 --algorithm cmaes --iv_scalar 4 --adaptive_scale  # DCT -> free per-phoneme coefficients
run ABL_fixed1 $FINAL --iv_scalar 1                                                   # adaptive -> fixed scale 1
run ABL_fixed2 $FINAL --iv_scalar 2                                                   # adaptive -> fixed scale 2
run ABL_random --basis jacobian --text_dct 8 --algorithm random --iv_scalar 4 --adaptive_scale  # CMA-ES -> random search
