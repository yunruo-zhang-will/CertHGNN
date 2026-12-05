#!/usr/bin/env bash
# Train clean models on CoauthorshipCora and evaluate HNIA against ALL test nodes.
# Models: HGNN, HGNNP, AllSet, UniSAGE, UniGAT, UniGIN, DHP
#
# Usage:
#   bash run_clean_hnia_all_models.sh
#
# To attack only the first N test nodes for a quick test, set NUM_TARGETS=N below.

set -uo pipefail

DATASET="CoauthorshipCora"
SEED=2026
MODEL_DIR="./models_rq2_1"
RESULTS_DIR="./results_rq2_1"

# Training settings (mirroring run_exp1_p_mode_p.sh)
HIDDEN=64
DROP=0.0
LR=0.001
WD=0.0
CRITERION="nll"
EPOCHS=200
PATIENCE=50
MIN_EPOCHS=100
EARLY_DELTA=0.002
N_PER_CLASS=50

# Attack settings
B_N=5
B_E1=5
B_E2=5
ATTACK_STEPS=30
ATTACK_LR=0.01
# Set to a number to attack only the first N test nodes; leave empty for all nodes.
NUM_TARGETS=""

MODELS=(
    "HGNN"
    "HGNNP"
    "AllSet"
    "UniSAGE"
    "UniGAT"
    "UniGIN"
    "DHP"
)

mkdir -p "${RESULTS_DIR}"

for MODEL in "${MODELS[@]}"; do
    printf '\n========================================\n'
    printf 'dataset=%s model=%s seed=%d\n' "${DATASET}" "${MODEL}" "${SEED}"
    printf '========================================\n'

    # 1. Train a clean model.
    python standard_train.py \
        -dataset "${DATASET}" \
        -model "${MODEL}" \
        -hidden ${HIDDEN} \
        -drop ${DROP} \
        -lr ${LR} \
        -wd ${WD} \
        -criterion "${CRITERION}" \
        -epochs ${EPOCHS} \
        -patience ${PATIENCE} \
        -min_epochs_before_early_stop ${MIN_EPOCHS} \
        -early_stop_min_delta ${EARLY_DELTA} \
        -seed ${SEED} \
        -n_per_class ${N_PER_CLASS} \
        -model_dir "${MODEL_DIR}" \
        || { echo "FAILED: training ${MODEL}"; continue; }

    # 2. Locate the just-trained model.
    MODEL_PATH=$(find "${MODEL_DIR}" -name "model.pth" -path "*${DATASET}_${MODEL}/*" | head -1)
    if [ -z "${MODEL_PATH}" ]; then
        echo "FAILED: cannot find trained model for ${MODEL}"
        continue
    fi
    echo "Found model: ${MODEL_PATH}"

    # 3. Run HNIA against all test nodes.
    OUT_DIR="${RESULTS_DIR}/${DATASET}_${MODEL}/bn${B_N}_be1${B_E1}_be2${B_E2}"
    mkdir -p "${OUT_DIR}"

    NUM_TARGETS_ARG=""
    if [ -n "${NUM_TARGETS}" ]; then
        NUM_TARGETS_ARG="-num_targets ${NUM_TARGETS}"
    fi

    python hnia.py \
        -dataset "${DATASET}" \
        -model "${MODEL}" \
        -hidden ${HIDDEN} \
        -drop ${DROP} \
        -lr ${LR} \
        -wd ${WD} \
        -criterion "${CRITERION}" \
        -seed ${SEED} \
        -n_per_class ${N_PER_CLASS} \
        -model_path "${MODEL_PATH}" \
        -b_n ${B_N} \
        -b_e1 ${B_E1} \
        -b_e2 ${B_E2} \
        -attack_steps ${ATTACK_STEPS} \
        -attack_lr ${ATTACK_LR} \
        -output_dir "${OUT_DIR}" \
        --skip_smoothed_eval \
        ${NUM_TARGETS_ARG} \
        || echo "FAILED: attack ${MODEL}"

done

printf '\n========================================\n'
echo "All experiments finished. Results are in ${RESULTS_DIR}/"
