#!/usr/bin/env bash
# Exp5: p_mode='p' on CoauthorshipCora, sweep over p x 7 models x 10 random seeds.
#
# Usage:
#   bash run_exp5_p_mode_p.sh
#
# Fixed settings (from run_exp1_p_mode_p.sh):
#   - dataset=CoauthorshipCora
#   - p_mode='p', pn=pe
#   - n_smoothing_train=1000, n_smoothing=10000
#   - max_b1=70, max_b2=70
#
# Random seeds are fixed (pre-generated, all < 10000) to make the sweep
# reproducible while checking that results do not depend on a single seed.
# No -force_training: each run reuses a cached trained model when available.
# nohup ./run_exp5_p_mode_p.sh > out_exp5.log 2>&1 &

set -uo pipefail

SEEDS=(
    6430
    3366
    8931
    2667
    9027
    2754
    5104
    9039
    4228
    3157
)

DATASET="CoauthorshipCora"

MODELS=(
    "UniSAGE"
    "UniGAT"
    "UniGIN"
    "HGNN"
    "HGNNP"
    "AllSet"
)

P_VALUES=(0.975)   #(0.99 0.975 0.95 0.9)

for p in "${P_VALUES[@]}"; do
    for model in "${MODELS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            printf '\n==== dataset=%s model=%s p=%s seed=%d ====\n' "$DATASET" "$model" "$p" "$seed"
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
                -seed $seed \
                -n_per_class 50 \
                -p_mode "p" \
                -pn $p \
                -pe $p \
                -n_smoothing_train 1000 \
                -n_smoothing 10000 \
                -max_b1 70 \
                -max_b2 70 \
                -model_dir "./models_exp5/" \
                -output_dir "./results_exp5/" \
                || echo "FAILED: dataset=$DATASET model=$model p=$p seed=$seed"
        done
    done
done
