#!/usr/bin/env bash
# Exp1: p_mode='p' sweep over 5 datasets x 7 models.
#
# Usage:
#   bash run_exp1_p_mode_p.sh
#
# Fixed settings (from run_test_p_mode_p.sh):
#   - p_mode='p', pn=pe=0.99
#   - n_smoothing_train=1000, n_smoothing=10000
#   - max_b1=30, max_b2=30
#   - seed=2026 (fixed to remove randomness)
#
# NOTE: the prompt asks for 6 models but lists 7 names; all 7 are included here,
# so the sweep is 5 x 7 = 35 combinations. Remove one model from the loop
# if you strictly need 30 combinations.

set -uo pipefail

SEED=2026

DATASETS=(
    "CoauthorshipCora"
    "Yelp3k"
    "IMDB4k"
    "News20"
    "CoauthorshipDBLP"
)  # 数据集由小到大

MODELS=(
    "DHP"
    "UniSAGE"
    "UniGAT"
    "UniGIN"
    "HGNN"
    "HGNNP"
    "AllSet"
)

for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
        printf '\n==== dataset=%s model=%s seed=%d ====\n' "$dataset" "$model" "$SEED"
        python main.py \
            -dataset "$dataset" \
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
            -pn 0.99 \
            -pe 0.99 \
            -n_smoothing_train 1000 \
            -n_smoothing 10000 \
            -max_b1 70 \
            -max_b2 70 \
            -model_dir "./models_rq1/" \
            -output_dir "./results_rq1/" \
            -force_training \
            || echo "FAILED: dataset=$dataset model=$model"
    done
done
