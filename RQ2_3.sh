#!/usr/bin/env bash
# Exp6: p_mode='p' sensitivity for HNIA attack on smoothed DHP (CoauthorshipCora).
#
# Usage:
#   bash run_exp6_p_mode_p.sh
#
# Sweep pn=pe over P_VALUES. For each p, train a smoothed DHP model with noisy
# proxy validation and certification enabled, then run HNIA with multiple
# attack budgets against all test nodes.

set -uo pipefail

DATASET="CoauthorshipCora"
SEED=2026
MODEL_DIR="./models"
RESULTS_DIR="./results_exp6_hnia_smoothed"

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
BASE_EVAL_SAMPLES=7

# Smoothing settings
P_MODE="p"
N_SMOOTHING_TRAIN=1000
N_SMOOTHING=1000

# Attack settings
ATTACK_STEPS=30
ATTACK_LR=0.01
# Set to a number to attack only the first N test nodes; leave empty for all nodes.
NUM_TARGETS=""

MODEL="DHP"

P_VALUES=(0.7 0.8 0.9 0.95 0.975 0.99)

# Attack budget combinations: (b_n, b_e1, b_e2)
ATTACK_BUDGETS=(
    "5 3 2"
    "10 5 5"
    "15 8 7"
    "20 10 10"
    "25 13 12"
)

mkdir -p "${RESULTS_DIR}"

for P in "${P_VALUES[@]}"; do
    printf '\n========================================\n'
    printf 'dataset=%s model=%s p=%s seed=%d\n' "${DATASET}" "${MODEL}" "${P}" "${SEED}"
    printf '========================================\n'

    # 1. Train a smoothed model with validation and certification.
    python main.py \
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
        -base_eval_samples ${BASE_EVAL_SAMPLES} \
        -seed ${SEED} \
        -n_per_class ${N_PER_CLASS} \
        -p_mode "${P_MODE}" \
        -pn ${P} \
        -pe ${P} \
        -n_smoothing_train ${N_SMOOTHING_TRAIN} \
        -n_smoothing ${N_SMOOTHING} \
        -model_dir "${MODEL_DIR}" \
        -output_dir "./results_1/" \
        || { echo "FAILED: training ${MODEL} p=${P}"; continue; }

    # 2. Locate the just-trained model.
    MODEL_PATH=$(find "${MODEL_DIR}" -name "model.pth" -path "*${DATASET}_${MODEL}/*" | head -1)
    if [ -z "${MODEL_PATH}" ]; then
        echo "FAILED: cannot find trained model for ${MODEL} p=${P}"
        continue
    fi
    echo "Found model: ${MODEL_PATH}"

    # 3. Run HNIA against all test nodes for each attack budget.
    for BUDGET in "${ATTACK_BUDGETS[@]}"; do
        read -r B_N B_E1 B_E2 <<< "${BUDGET}"

        OUT_DIR="${RESULTS_DIR}/${DATASET}_${MODEL}/p${P}_bn${B_N}_be1${B_E1}_be2${B_E2}"
        mkdir -p "${OUT_DIR}"

        NUM_TARGETS_ARG=""
        if [ -n "${NUM_TARGETS}" ]; then
            NUM_TARGETS_ARG="-num_targets ${NUM_TARGETS}"
        fi

        printf '\n---- attack budget: bn=%s be1=%s be2=%s ----\n' "${B_N}" "${B_E1}" "${B_E2}"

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
            -p_mode "${P_MODE}" \
            -pn ${P} \
            -pe ${P} \
            -n_smoothing ${N_SMOOTHING} \
            -model_path "${MODEL_PATH}" \
            -b_n ${B_N} \
            -b_e1 ${B_E1} \
            -b_e2 ${B_E2} \
            -attack_steps ${ATTACK_STEPS} \
            -attack_lr ${ATTACK_LR} \
            -output_dir "${OUT_DIR}" \
            ${NUM_TARGETS_ARG} \
            || echo "FAILED: attack ${MODEL} p=${P} bn=${B_N} be1=${B_E1} be2=${B_E2}"
    done
done

printf '\n========================================\n'
echo "All experiments finished. Results are in ${RESULTS_DIR}/"
