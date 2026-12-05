#!/usr/bin/env bash
# Exp3: p_mode='p' sensitivity analysis on CoauthorshipCora over models and n_smoothing.
#
# Usage:
#   bash run_exp3_p_mode_p.sh
#
# Sweep 6 models x 4 pn=pe probabilities x 7 n_smoothing values -> 168 combinations.
# All other hyper-parameters are kept identical to run_exp1_p_mode_p.sh.

set -uo pipefail

SEED=2026
DATASET="CoauthorshipCora"

MODELS=(
    "DHP"
)

P_VALUES=(0.9 0.95 0.975 0.99)

N_SMOOTHING_VALUES=(100 200 500 1000 2000 5000 10000)

for model in "${MODELS[@]}"; do
    for p in "${P_VALUES[@]}"; do
        for n_smoothing in "${N_SMOOTHING_VALUES[@]}"; do
            printf '\n==== dataset=%s model=%s p=%s n_smoothing=%s seed=%d ====\n' "$DATASET" "$model" "$p" "$n_smoothing" "$SEED"
            python main.py \
                -dataset "$DATASET" \
                -model "$model" \
                -hidden 64 \
                -drop 0.0 \
                -lr 0.001 \
                -wd 0.0 \
                -criterion "nll" \
                -epochs 200 \
                -patience 50 \
                -min_epochs_before_early_stop 100 \
                -early_stop_min_delta 0.002 \
                -base_eval_samples 7 \
                -seed $SEED \
                -n_per_class 50 \
                -p_mode "p" \
                -pn $p \
                -pe $p \
                -n_smoothing_train 1000 \
                -n_smoothing $n_smoothing \
                -max_b1 70 \
                -max_b2 70 \
                -model_dir "./models_rq4_2/" \
                -output_dir "./results_rq2/" \
                || echo "FAILED: dataset=$DATASET model=$model p=$p n_smoothing=$n_smoothing"
        done
    done
done
